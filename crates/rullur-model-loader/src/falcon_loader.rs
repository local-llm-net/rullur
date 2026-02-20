//! Falcon weight loading utilities
//!
//! Falcon uses a unique architecture with:
//! - ALiBi positional encoding (not RoPE)
//! - Multi-Query Attention (MQA) for 7B, GQA for 40B/180B
//! - Parallel attention/MLP computation
//! - Fused query_key_value projection
//!
//! HuggingFace weight naming convention:
//! - transformer.word_embeddings.weight
//! - transformer.h.{i}.input_layernorm.weight
//! - transformer.h.{i}.input_layernorm.bias
//! - transformer.h.{i}.self_attention.query_key_value.weight
//! - transformer.h.{i}.self_attention.dense.weight
//! - transformer.h.{i}.mlp.dense_h_to_4h.weight
//! - transformer.h.{i}.mlp.dense_4h_to_h.weight
//! - transformer.ln_f.weight
//! - transformer.ln_f.bias
//! - lm_head.weight

use crate::ModelWeights;

/// Weight names for the full Falcon model
pub struct FalconWeightNames {
    /// Token embedding weight name
    pub token_embeddings: String,

    /// Weight names for each layer
    pub layers: Vec<FalconLayerWeightNames>,

    /// Final LayerNorm weight
    pub final_norm_weight: String,
    /// Final LayerNorm bias
    pub final_norm_bias: String,

    /// LM head weight name
    pub lm_head: String,
}

/// Weight names for a single Falcon layer
#[derive(Clone)]
pub struct FalconLayerWeightNames {
    // Input LayerNorm (Falcon uses LayerNorm, not RMSNorm)
    pub input_norm_weight: String,
    pub input_norm_bias: String,

    // Fused QKV projection (Falcon fuses Q, K, V into single weight)
    pub qkv_weight: String,

    // Output projection
    pub o_proj: String,

    // MLP weights (parallel with attention in Falcon)
    pub mlp_up: String,   // dense_h_to_4h
    pub mlp_down: String, // dense_4h_to_h

    // Some Falcon variants have separate MLP LayerNorm
    pub mlp_norm_weight: Option<String>,
    pub mlp_norm_bias: Option<String>,
}

impl FalconWeightNames {
    /// Create weight names for Falcon model
    ///
    /// # Arguments
    /// * `num_layers` - Total number of transformer layers
    /// * `new_decoder_arch` - Whether to use new decoder architecture (separate MLP norm)
    pub fn new(num_layers: usize, new_decoder_arch: bool) -> Self {
        let mut layers = Vec::with_capacity(num_layers);

        for layer_idx in 0..num_layers {
            let (mlp_norm_weight, mlp_norm_bias) = if new_decoder_arch {
                (
                    Some(format!(
                        "transformer.h.{}.post_attention_layernorm.weight",
                        layer_idx
                    )),
                    Some(format!(
                        "transformer.h.{}.post_attention_layernorm.bias",
                        layer_idx
                    )),
                )
            } else {
                (None, None)
            };

            layers.push(FalconLayerWeightNames {
                input_norm_weight: format!(
                    "transformer.h.{}.input_layernorm.weight",
                    layer_idx
                ),
                input_norm_bias: format!("transformer.h.{}.input_layernorm.bias", layer_idx),
                qkv_weight: format!(
                    "transformer.h.{}.self_attention.query_key_value.weight",
                    layer_idx
                ),
                o_proj: format!("transformer.h.{}.self_attention.dense.weight", layer_idx),
                mlp_up: format!("transformer.h.{}.mlp.dense_h_to_4h.weight", layer_idx),
                mlp_down: format!("transformer.h.{}.mlp.dense_4h_to_h.weight", layer_idx),
                mlp_norm_weight,
                mlp_norm_bias,
            });
        }

        Self {
            token_embeddings: "transformer.word_embeddings.weight".to_string(),
            layers,
            final_norm_weight: "transformer.ln_f.weight".to_string(),
            final_norm_bias: "transformer.ln_f.bias".to_string(),
            lm_head: "lm_head.weight".to_string(),
        }
    }

    /// Create weight names for Falcon 7B
    ///
    /// - 32 layers
    /// - MQA (1 KV head)
    /// - No separate MLP norm (old architecture)
    pub fn falcon_7b() -> Self {
        Self::new(32, false)
    }

    /// Create weight names for Falcon 40B
    ///
    /// - 60 layers
    /// - GQA (8 KV heads)
    /// - New decoder architecture with separate MLP norm
    pub fn falcon_40b() -> Self {
        Self::new(60, true)
    }

    /// Create weight names for Falcon 180B
    ///
    /// - 80 layers
    /// - GQA (8 KV heads)
    /// - New decoder architecture
    pub fn falcon_180b() -> Self {
        Self::new(80, true)
    }

    /// Get all weight names in order
    pub fn all_names(&self) -> Vec<&str> {
        let mut names = Vec::new();

        names.push(self.token_embeddings.as_str());

        for layer in &self.layers {
            names.push(layer.input_norm_weight.as_str());
            names.push(layer.input_norm_bias.as_str());
            names.push(layer.qkv_weight.as_str());
            names.push(layer.o_proj.as_str());
            names.push(layer.mlp_up.as_str());
            names.push(layer.mlp_down.as_str());

            if let Some(ref w) = layer.mlp_norm_weight {
                names.push(w.as_str());
            }
            if let Some(ref b) = layer.mlp_norm_bias {
                names.push(b.as_str());
            }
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

    /// Check if using new decoder architecture
    pub fn uses_new_decoder_arch(&self) -> bool {
        self.layers
            .first()
            .map(|l| l.mlp_norm_weight.is_some())
            .unwrap_or(false)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_falcon_7b_weight_names() {
        let names = FalconWeightNames::falcon_7b();

        assert_eq!(names.token_embeddings, "transformer.word_embeddings.weight");
        assert_eq!(names.layers.len(), 32);
        assert_eq!(names.final_norm_weight, "transformer.ln_f.weight");
        assert_eq!(names.lm_head, "lm_head.weight");

        // Check layer 0 weight names
        assert_eq!(
            names.layers[0].qkv_weight,
            "transformer.h.0.self_attention.query_key_value.weight"
        );
        assert_eq!(
            names.layers[0].mlp_up,
            "transformer.h.0.mlp.dense_h_to_4h.weight"
        );

        // 7B uses old architecture (no separate MLP norm)
        assert!(!names.uses_new_decoder_arch());
        assert!(names.layers[0].mlp_norm_weight.is_none());
    }

    #[test]
    fn test_falcon_40b_weight_names() {
        let names = FalconWeightNames::falcon_40b();

        assert_eq!(names.layers.len(), 60);

        // 40B uses new architecture with separate MLP norm
        assert!(names.uses_new_decoder_arch());
        assert!(names.layers[0].mlp_norm_weight.is_some());
        assert_eq!(
            names.layers[0].mlp_norm_weight.as_ref().unwrap(),
            "transformer.h.0.post_attention_layernorm.weight"
        );
    }

    #[test]
    fn test_falcon_180b_weight_names() {
        let names = FalconWeightNames::falcon_180b();

        assert_eq!(names.layers.len(), 80);
        assert!(names.uses_new_decoder_arch());
    }

    #[test]
    fn test_all_names_count_7b() {
        let names = FalconWeightNames::falcon_7b();
        let all = names.all_names();

        // Per layer (old arch): input_norm_w, input_norm_b, qkv, o, mlp_up, mlp_down = 6
        // Global: embed + final_norm_w + final_norm_b + lm_head = 4
        // Total: 32 * 6 + 4 = 196
        assert_eq!(all.len(), 196);
    }

    #[test]
    fn test_all_names_count_40b() {
        let names = FalconWeightNames::falcon_40b();
        let all = names.all_names();

        // Per layer (new arch): input_norm_w, input_norm_b, qkv, o, mlp_up, mlp_down, mlp_norm_w, mlp_norm_b = 8
        // Global: embed + final_norm_w + final_norm_b + lm_head = 4
        // Total: 60 * 8 + 4 = 484
        assert_eq!(all.len(), 484);
    }
}
