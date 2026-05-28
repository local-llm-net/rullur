//! Llama weight loading utilities

use crate::ModelWeights;

/// Get weight names for the full Llama model
pub struct LlamaWeightNames {
    /// Token embedding weight name
    pub token_embeddings: String,

    /// Weight names for each layer
    pub layers: Vec<LlamaLayerWeightNames>,

    /// Final norm weight name
    pub final_norm: String,

    /// LM head weight name (None if tied to embed_tokens)
    pub lm_head: Option<String>,

    /// Whether lm_head is tied to embed_tokens
    pub tied_weights: bool,
}

/// Weight names for a single Llama layer
#[derive(Clone)]
pub struct LlamaLayerWeightNames {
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

impl LlamaWeightNames {
    /// Create weight names for Llama model
    pub fn new(num_layers: usize, tied_weights: bool) -> Self {
        let mut layers = Vec::with_capacity(num_layers);
        for layer_idx in 0..num_layers {
            layers.push(LlamaLayerWeightNames {
                attn_norm: format!("model.layers.{}.input_layernorm.weight", layer_idx),
                q_proj: format!("model.layers.{}.self_attn.q_proj.weight", layer_idx),
                k_proj: format!("model.layers.{}.self_attn.k_proj.weight", layer_idx),
                v_proj: format!("model.layers.{}.self_attn.v_proj.weight", layer_idx),
                o_proj: format!("model.layers.{}.self_attn.o_proj.weight", layer_idx),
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
        let names = LlamaWeightNames::new(2, false);

        assert_eq!(names.token_embeddings, "model.embed_tokens.weight");
        assert_eq!(names.layers.len(), 2);
        assert_eq!(
            names.layers[0].q_proj,
            "model.layers.0.self_attn.q_proj.weight"
        );
        assert_eq!(
            names.layers[1].gate_proj,
            "model.layers.1.mlp.gate_proj.weight"
        );
        assert_eq!(names.final_norm, "model.norm.weight");
        assert_eq!(names.lm_head, Some("lm_head.weight".to_string()));
        assert!(!names.tied_weights);
    }

    #[test]
    fn test_weight_names_tied() {
        let names = LlamaWeightNames::new(2, true);
        assert!(names.lm_head.is_none());
        assert!(names.tied_weights);
    }

    #[test]
    fn test_all_names_count() {
        let names = LlamaWeightNames::new(32, false);
        let all = names.all_names();

        // token_emb + (9 per layer * 32) + final_norm + lm_head = 1 + 288 + 1 + 1 = 291
        assert_eq!(all.len(), 291);
    }

    #[test]
    fn test_all_names_count_tied() {
        let names = LlamaWeightNames::new(32, true);
        let all = names.all_names();

        // token_emb + (9 per layer * 32) + final_norm = 1 + 288 + 1 = 290
        assert_eq!(all.len(), 290);
    }

    #[test]
    fn test_tinyllama_weight_count() {
        // TinyLlama: 22 layers, tied_word_embeddings=true.
        // token_emb + 9*22 + final_norm = 1 + 198 + 1 = 200.
        let names = LlamaWeightNames::new(22, true);
        assert_eq!(names.all_names().len(), 200);
        assert!(names.lm_head.is_none(), "TinyLlama ties lm_head to embed");
    }

    #[test]
    fn test_llama3_1_8b_weight_count() {
        // Llama-3.1-8B: 32 layers, tie_word_embeddings=false.
        // token_emb + 9*32 + final_norm + lm_head = 1 + 288 + 1 + 1 = 291.
        let names = LlamaWeightNames::new(32, false);
        assert_eq!(names.all_names().len(), 291);
        assert_eq!(
            names.lm_head,
            Some("lm_head.weight".to_string()),
            "Llama-3.1 has a separate lm_head"
        );
    }

    #[test]
    fn test_layer_indices_are_zero_based_contiguous() {
        let names = LlamaWeightNames::new(5, false);
        for (i, layer) in names.layers.iter().enumerate() {
            assert!(
                layer.q_proj.contains(&format!("layers.{}.", i)),
                "layer {} q_proj name mismatch: {}",
                i,
                layer.q_proj
            );
            assert!(
                layer.down_proj.contains(&format!("layers.{}.", i)),
                "layer {} down_proj name mismatch: {}",
                i,
                layer.down_proj
            );
        }
    }

    #[test]
    fn test_all_names_are_unique() {
        // Hidden invariant: every weight name across all layers must be unique
        // so the weight store can use them as keys without collisions.
        let names = LlamaWeightNames::new(10, false);
        let all: Vec<&str> = names.all_names();
        let unique: std::collections::HashSet<&str> = all.iter().copied().collect();
        assert_eq!(
            all.len(),
            unique.len(),
            "weight name collision detected; got {} names but only {} unique",
            all.len(),
            unique.len()
        );
    }

    #[test]
    fn test_per_layer_count_is_nine() {
        // The 9 per-layer weights: attn_norm, q/k/v/o_proj, mlp_norm,
        // gate/up/down_proj. Lock this constant so a refactor that adds
        // or removes a weight without updating call-sites is caught.
        let names = LlamaWeightNames::new(1, true);
        assert_eq!(names.layers.len(), 1);
        let n0 = names.layers[0].clone();
        // Each field must be a distinct, non-empty path.
        let per_layer = [
            n0.attn_norm,
            n0.q_proj,
            n0.k_proj,
            n0.v_proj,
            n0.o_proj,
            n0.mlp_norm,
            n0.gate_proj,
            n0.up_proj,
            n0.down_proj,
        ];
        assert_eq!(per_layer.len(), 9);
        for name in &per_layer {
            assert!(!name.is_empty());
        }
        let unique: std::collections::HashSet<&String> = per_layer.iter().collect();
        assert_eq!(unique.len(), 9);
    }
}
