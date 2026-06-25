//! Qwen weight loading utilities
//!
//! Qwen uses:
//! - SwiGLU activation (same as LLaMA/Mistral)
//! - GQA with various ratios (7:1, 8:1, etc.)
//! - Extended RoPE theta (1M instead of 10K)
//! - Optional attention biases (some models have them, some don't)
//!
//! Weight format is similar to LLaMA but with optional bias terms.

use crate::ModelWeights;

/// Get weight names for the full Qwen model
pub struct QwenWeightNames {
    /// Token embedding weight name
    pub token_embeddings: String,

    /// Weight names for each layer
    pub layers: Vec<QwenLayerWeightNames>,

    /// Final norm weight name
    pub final_norm: String,

    /// LM head weight name
    pub lm_head: String,

    /// Whether attention biases are used
    pub has_attention_bias: bool,

    /// Whether lm_head is tied to token_embeddings (no on-disk lm_head.weight
    /// when tied, e.g. Qwen2.5-0.5B). When true, `lm_head` is omitted from the
    /// name lists (the graph reuses `token_embeddings`).
    pub tie_word_embeddings: bool,
}

/// Weight names for a single Qwen layer
#[derive(Clone)]
pub struct QwenLayerWeightNames {
    pub attn_norm: String,
    pub q_proj_weight: String,
    pub q_proj_bias: Option<String>,
    pub k_proj_weight: String,
    pub k_proj_bias: Option<String>,
    pub v_proj_weight: String,
    pub v_proj_bias: Option<String>,
    pub o_proj_weight: String,
    pub mlp_norm: String,
    pub gate_proj: String,
    pub up_proj: String,
    pub down_proj: String,
}

impl QwenWeightNames {
    /// Create weight names for Qwen model
    ///
    /// HuggingFace naming convention for Qwen:
    /// - model.embed_tokens.weight
    /// - model.layers.{i}.input_layernorm.weight
    /// - model.layers.{i}.self_attn.q_proj.weight
    /// - model.layers.{i}.self_attn.q_proj.bias (optional)
    /// - model.layers.{i}.self_attn.k_proj.weight
    /// - model.layers.{i}.self_attn.k_proj.bias (optional)
    /// - model.layers.{i}.self_attn.v_proj.weight
    /// - model.layers.{i}.self_attn.v_proj.bias (optional)
    /// - model.layers.{i}.self_attn.o_proj.weight
    /// - model.layers.{i}.post_attention_layernorm.weight
    /// - model.layers.{i}.mlp.gate_proj.weight
    /// - model.layers.{i}.mlp.up_proj.weight
    /// - model.layers.{i}.mlp.down_proj.weight
    /// - model.norm.weight
    /// - lm_head.weight
    pub fn new(
        num_layers: usize,
        has_attention_bias: bool,
        tie_word_embeddings: bool,
    ) -> Self {
        let mut layers = Vec::with_capacity(num_layers);
        for layer_idx in 0..num_layers {
            layers.push(QwenLayerWeightNames {
                attn_norm: format!("model.layers.{}.input_layernorm.weight", layer_idx),
                q_proj_weight: format!("model.layers.{}.self_attn.q_proj.weight", layer_idx),
                q_proj_bias: if has_attention_bias {
                    Some(format!("model.layers.{}.self_attn.q_proj.bias", layer_idx))
                } else {
                    None
                },
                k_proj_weight: format!("model.layers.{}.self_attn.k_proj.weight", layer_idx),
                k_proj_bias: if has_attention_bias {
                    Some(format!("model.layers.{}.self_attn.k_proj.bias", layer_idx))
                } else {
                    None
                },
                v_proj_weight: format!("model.layers.{}.self_attn.v_proj.weight", layer_idx),
                v_proj_bias: if has_attention_bias {
                    Some(format!("model.layers.{}.self_attn.v_proj.bias", layer_idx))
                } else {
                    None
                },
                o_proj_weight: format!("model.layers.{}.self_attn.o_proj.weight", layer_idx),
                mlp_norm: format!("model.layers.{}.post_attention_layernorm.weight", layer_idx),
                gate_proj: format!("model.layers.{}.mlp.gate_proj.weight", layer_idx),
                up_proj: format!("model.layers.{}.mlp.up_proj.weight", layer_idx),
                down_proj: format!("model.layers.{}.mlp.down_proj.weight", layer_idx),
            });
        }

        Self {
            token_embeddings: "model.embed_tokens.weight".to_string(),
            layers,
            final_norm: "model.norm.weight".to_string(),
            lm_head: "lm_head.weight".to_string(),
            has_attention_bias,
            tie_word_embeddings,
        }
    }

    /// Get all weight names in order (weights only, no biases)
    pub fn all_weight_names(&self) -> Vec<&str> {
        let mut names = Vec::new();

        names.push(self.token_embeddings.as_str());

        for layer in &self.layers {
            names.push(layer.attn_norm.as_str());
            names.push(layer.q_proj_weight.as_str());
            names.push(layer.k_proj_weight.as_str());
            names.push(layer.v_proj_weight.as_str());
            names.push(layer.o_proj_weight.as_str());
            names.push(layer.mlp_norm.as_str());
            names.push(layer.gate_proj.as_str());
            names.push(layer.up_proj.as_str());
            names.push(layer.down_proj.as_str());
        }

        names.push(self.final_norm.as_str());
        if !self.tie_word_embeddings {
            names.push(self.lm_head.as_str());
        }

        names
    }

    /// Get all weight names including biases (if present)
    pub fn all_names(&self) -> Vec<&str> {
        let mut names = Vec::new();

        names.push(self.token_embeddings.as_str());

        for layer in &self.layers {
            names.push(layer.attn_norm.as_str());
            names.push(layer.q_proj_weight.as_str());
            if let Some(ref bias) = layer.q_proj_bias {
                names.push(bias.as_str());
            }
            names.push(layer.k_proj_weight.as_str());
            if let Some(ref bias) = layer.k_proj_bias {
                names.push(bias.as_str());
            }
            names.push(layer.v_proj_weight.as_str());
            if let Some(ref bias) = layer.v_proj_bias {
                names.push(bias.as_str());
            }
            names.push(layer.o_proj_weight.as_str());
            names.push(layer.mlp_norm.as_str());
            names.push(layer.gate_proj.as_str());
            names.push(layer.up_proj.as_str());
            names.push(layer.down_proj.as_str());
        }

        names.push(self.final_norm.as_str());
        if !self.tie_word_embeddings {
            names.push(self.lm_head.as_str());
        }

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
    fn test_weight_names_no_bias() {
        let names = QwenWeightNames::new(2, false, false);

        assert_eq!(names.token_embeddings, "model.embed_tokens.weight");
        assert_eq!(names.layers.len(), 2);
        assert_eq!(
            names.layers[0].q_proj_weight,
            "model.layers.0.self_attn.q_proj.weight"
        );
        assert!(names.layers[0].q_proj_bias.is_none());
        assert_eq!(
            names.layers[0].gate_proj,
            "model.layers.0.mlp.gate_proj.weight"
        );
        assert_eq!(names.final_norm, "model.norm.weight");
        assert_eq!(names.lm_head, "lm_head.weight");
    }

    #[test]
    fn test_weight_names_with_bias() {
        let names = QwenWeightNames::new(2, true, false);

        assert!(names.layers[0].q_proj_bias.is_some());
        assert_eq!(
            names.layers[0].q_proj_bias,
            Some("model.layers.0.self_attn.q_proj.bias".to_string())
        );
        assert!(names.layers[1].k_proj_bias.is_some());
    }

    #[test]
    fn test_all_names_count_no_bias() {
        let names = QwenWeightNames::new(24, false, false);
        let all = names.all_names();

        // token_emb + (9 per layer * 24) + final_norm + lm_head = 1 + 216 + 1 + 1 = 219
        // Per layer: attn_norm + q + k + v + o + mlp_norm + gate + up + down = 9
        assert_eq!(all.len(), 219);
    }

    #[test]
    fn test_all_names_count_with_bias() {
        let names = QwenWeightNames::new(24, true, false);
        let all = names.all_names();

        // token_emb + (12 per layer * 24) + final_norm + lm_head = 1 + 288 + 1 + 1 = 291
        // Per layer: attn_norm + q_w + q_b + k_w + k_b + v_w + v_b + o + mlp_norm + gate + up + down = 12
        assert_eq!(all.len(), 291);
    }

    #[test]
    fn test_qwen2_5_0_5b() {
        // The REAL Qwen2.5-0.5B checkpoint: tied embeddings + q/k/v attention
        // bias (72 bias tensors; verified from model.safetensors). The name
        // list must omit lm_head (tied) and include the 3 biases/layer →
        // token_emb + 12*24 + final_norm = 1 + 288 + 1 = 290 names, matching
        // the 290 on-disk tensors. See docs/findings/QWEN_SERVING_BLOCKERS.md.
        let names = QwenWeightNames::new(24, true, true);
        assert_eq!(names.layers.len(), 24);
        assert!(names.has_attention_bias);
        assert!(names.tie_word_embeddings);
        assert_eq!(names.all_names().len(), 290);
    }
}
