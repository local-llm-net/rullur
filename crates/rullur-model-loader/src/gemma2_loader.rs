//! Gemma-2 weight loading utilities
//!
//! Gemma-2 features:
//! - Alternating attention: sliding window + global attention per layer
//! - GQA (more KV heads than Gemma-1's MQA)
//! - GeGLU activation (GELU-gated)
//! - Post-norm (not pre-norm like most models)
//! - RMSNorm
//! - Logit soft-capping
//! - Tied embedding weights

use crate::ModelWeights;

/// Get weight names for the full Gemma-2 model
pub struct Gemma2WeightNames {
    /// Token embedding weight name
    pub token_embeddings: String,

    /// Weight names for each layer
    pub layers: Vec<Gemma2LayerWeightNames>,

    /// Final norm weight name
    pub final_norm: String,

    /// LM head weight name (None if tied to embed_tokens)
    pub lm_head: Option<String>,

    /// Whether lm_head is tied to embed_tokens
    pub tied_weights: bool,
}

/// Weight names for a single Gemma-2 layer
#[derive(Clone)]
pub struct Gemma2LayerWeightNames {
    pub pre_attn_norm: String,
    pub post_attn_norm: String,
    pub pre_ffn_norm: String,
    pub post_ffn_norm: String,
    pub q_proj: String,
    pub k_proj: String,
    pub v_proj: String,
    pub o_proj: String,
    pub gate_proj: String,
    pub up_proj: String,
    pub down_proj: String,
}

impl Gemma2WeightNames {
    /// Create weight names for Gemma-2 model
    ///
    /// HuggingFace naming convention for Gemma-2:
    /// - model.embed_tokens.weight
    /// - model.layers.{i}.input_layernorm.weight (pre_attn_norm)
    /// - model.layers.{i}.post_attention_layernorm.weight
    /// - model.layers.{i}.pre_feedforward_layernorm.weight
    /// - model.layers.{i}.post_feedforward_layernorm.weight
    /// - model.layers.{i}.self_attn.q_proj.weight
    /// - model.layers.{i}.self_attn.k_proj.weight
    /// - model.layers.{i}.self_attn.v_proj.weight
    /// - model.layers.{i}.self_attn.o_proj.weight
    /// - model.layers.{i}.mlp.gate_proj.weight
    /// - model.layers.{i}.mlp.up_proj.weight
    /// - model.layers.{i}.mlp.down_proj.weight
    /// - model.norm.weight
    /// - lm_head.weight (may be absent if tied)
    pub fn new(num_layers: usize, tied_weights: bool) -> Self {
        let mut layers = Vec::with_capacity(num_layers);
        for layer_idx in 0..num_layers {
            layers.push(Gemma2LayerWeightNames {
                pre_attn_norm: format!("model.layers.{}.input_layernorm.weight", layer_idx),
                post_attn_norm: format!(
                    "model.layers.{}.post_attention_layernorm.weight",
                    layer_idx
                ),
                pre_ffn_norm: format!(
                    "model.layers.{}.pre_feedforward_layernorm.weight",
                    layer_idx
                ),
                post_ffn_norm: format!(
                    "model.layers.{}.post_feedforward_layernorm.weight",
                    layer_idx
                ),
                q_proj: format!("model.layers.{}.self_attn.q_proj.weight", layer_idx),
                k_proj: format!("model.layers.{}.self_attn.k_proj.weight", layer_idx),
                v_proj: format!("model.layers.{}.self_attn.v_proj.weight", layer_idx),
                o_proj: format!("model.layers.{}.self_attn.o_proj.weight", layer_idx),
                gate_proj: format!("model.layers.{}.mlp.gate_proj.weight", layer_idx),
                up_proj: format!("model.layers.{}.mlp.up_proj.weight", layer_idx),
                down_proj: format!("model.layers.{}.mlp.down_proj.weight", layer_idx),
            });
        }

        Self {
            token_embeddings: "model.embed_tokens.weight".to_string(),
            layers,
            final_norm: "model.norm.weight".to_string(),
            lm_head: if tied_weights {
                None
            } else {
                Some("lm_head.weight".to_string())
            },
            tied_weights,
        }
    }

    /// Get all weight names in order
    pub fn all_names(&self) -> Vec<&str> {
        let mut names = Vec::new();

        names.push(self.token_embeddings.as_str());

        for layer in &self.layers {
            names.push(layer.pre_attn_norm.as_str());
            names.push(layer.q_proj.as_str());
            names.push(layer.k_proj.as_str());
            names.push(layer.v_proj.as_str());
            names.push(layer.o_proj.as_str());
            names.push(layer.post_attn_norm.as_str());
            names.push(layer.pre_ffn_norm.as_str());
            names.push(layer.gate_proj.as_str());
            names.push(layer.up_proj.as_str());
            names.push(layer.down_proj.as_str());
            names.push(layer.post_ffn_norm.as_str());
        }

        names.push(self.final_norm.as_str());

        if let Some(ref lm_head) = self.lm_head {
            names.push(lm_head.as_str());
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
    fn test_weight_names() {
        let names = Gemma2WeightNames::new(2, false);

        assert_eq!(names.token_embeddings, "model.embed_tokens.weight");
        assert_eq!(names.layers.len(), 2);
        assert_eq!(
            names.layers[0].q_proj,
            "model.layers.0.self_attn.q_proj.weight"
        );
        assert_eq!(
            names.layers[0].pre_ffn_norm,
            "model.layers.0.pre_feedforward_layernorm.weight"
        );
        assert_eq!(
            names.layers[1].post_ffn_norm,
            "model.layers.1.post_feedforward_layernorm.weight"
        );
        assert_eq!(names.final_norm, "model.norm.weight");
        assert_eq!(names.lm_head, Some("lm_head.weight".to_string()));
    }

    #[test]
    fn test_weight_names_tied() {
        let names = Gemma2WeightNames::new(2, true);

        assert!(names.lm_head.is_none());
        assert!(names.tied_weights);
    }

    #[test]
    fn test_all_names_count() {
        let names = Gemma2WeightNames::new(42, false);
        let all = names.all_names();

        // token_emb + (11 per layer * 42) + final_norm + lm_head = 1 + 462 + 1 + 1 = 465
        assert_eq!(all.len(), 465);
    }

    #[test]
    fn test_all_names_count_tied() {
        let names = Gemma2WeightNames::new(42, true);
        let all = names.all_names();

        // token_emb + (11 per layer * 42) + final_norm = 1 + 462 + 1 = 464
        assert_eq!(all.len(), 464);
    }
}
