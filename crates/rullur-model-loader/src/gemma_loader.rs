//! Gemma weight loading utilities
//!
//! Gemma uses:
//! - GELU activation (not SwiGLU like LLaMA)
//! - Multi-Query Attention (MQA) with 1 KV head shared across all Q heads
//! - Large vocabulary (256K)
//! - Weight tying: lm_head often tied to embed_tokens
//!
//! Gemma has separate projections (not fused like Phi-3).

use crate::ModelWeights;

/// Get weight names for the full Gemma model
pub struct GemmaWeightNames {
    /// Token embedding weight name
    pub token_embeddings: String,

    /// Weight names for each layer
    pub layers: Vec<GemmaLayerWeightNames>,

    /// Final norm weight name
    pub final_norm: String,

    /// LM head weight name (may be tied to embed_tokens)
    pub lm_head: Option<String>,

    /// Whether lm_head is tied to embed_tokens
    pub tied_weights: bool,
}

/// Weight names for a single Gemma layer
#[derive(Clone)]
pub struct GemmaLayerWeightNames {
    pub attn_norm: String,
    pub q_proj: String,
    pub k_proj: String,
    pub v_proj: String,
    pub o_proj: String,
    pub mlp_norm: String,
    pub gate_proj: String,
    pub up_proj: String,
    pub down_proj: String,
}

impl GemmaWeightNames {
    /// Create weight names for Gemma model
    ///
    /// HuggingFace naming convention for Gemma:
    /// - model.embed_tokens.weight
    /// - model.layers.{i}.input_layernorm.weight
    /// - model.layers.{i}.self_attn.q_proj.weight
    /// - model.layers.{i}.self_attn.k_proj.weight
    /// - model.layers.{i}.self_attn.v_proj.weight
    /// - model.layers.{i}.self_attn.o_proj.weight
    /// - model.layers.{i}.post_attention_layernorm.weight
    /// - model.layers.{i}.mlp.gate_proj.weight
    /// - model.layers.{i}.mlp.up_proj.weight
    /// - model.layers.{i}.mlp.down_proj.weight
    /// - model.norm.weight
    /// - lm_head.weight (may be absent if tied)
    pub fn new(num_layers: usize, tied_weights: bool) -> Self {
        let mut layers = Vec::with_capacity(num_layers);
        for layer_idx in 0..num_layers {
            layers.push(GemmaLayerWeightNames {
                attn_norm: format!("model.layers.{}.input_layernorm.weight", layer_idx),
                q_proj: format!("model.layers.{}.self_attn.q_proj.weight", layer_idx),
                k_proj: format!("model.layers.{}.self_attn.k_proj.weight", layer_idx),
                v_proj: format!("model.layers.{}.self_attn.v_proj.weight", layer_idx),
                o_proj: format!("model.layers.{}.self_attn.o_proj.weight", layer_idx),
                mlp_norm: format!(
                    "model.layers.{}.post_attention_layernorm.weight",
                    layer_idx
                ),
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
            names.push(layer.attn_norm.as_str());
            names.push(layer.q_proj.as_str());
            names.push(layer.k_proj.as_str());
            names.push(layer.v_proj.as_str());
            names.push(layer.o_proj.as_str());
            names.push(layer.mlp_norm.as_str());
            names.push(layer.gate_proj.as_str());
            names.push(layer.up_proj.as_str());
            names.push(layer.down_proj.as_str());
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
        let names = GemmaWeightNames::new(2, false);

        assert_eq!(names.token_embeddings, "model.embed_tokens.weight");
        assert_eq!(names.layers.len(), 2);
        assert_eq!(
            names.layers[0].q_proj,
            "model.layers.0.self_attn.q_proj.weight"
        );
        assert_eq!(
            names.layers[0].gate_proj,
            "model.layers.0.mlp.gate_proj.weight"
        );
        assert_eq!(
            names.layers[1].o_proj,
            "model.layers.1.self_attn.o_proj.weight"
        );
        assert_eq!(names.final_norm, "model.norm.weight");
        assert_eq!(names.lm_head, Some("lm_head.weight".to_string()));
    }

    #[test]
    fn test_weight_names_tied() {
        let names = GemmaWeightNames::new(2, true);

        assert!(names.lm_head.is_none());
        assert!(names.tied_weights);
    }

    #[test]
    fn test_all_names_count() {
        let names = GemmaWeightNames::new(18, false);
        let all = names.all_names();

        // token_emb + (9 per layer * 18) + final_norm + lm_head = 1 + 162 + 1 + 1 = 165
        // Per layer: attn_norm + q + k + v + o + mlp_norm + gate + up + down = 9
        assert_eq!(all.len(), 165);
    }

    #[test]
    fn test_all_names_count_tied() {
        let names = GemmaWeightNames::new(18, true);
        let all = names.all_names();

        // token_emb + (9 per layer * 18) + final_norm = 1 + 162 + 1 = 164
        // No lm_head when tied
        assert_eq!(all.len(), 164);
    }
}
