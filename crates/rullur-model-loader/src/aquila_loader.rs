//! Aquila weight loading utilities
//!
//! Aquila is a Chinese-English bilingual LLM with:
//! - LLaMA-like architecture
//! - Different weight naming convention (transformer.h.{i}.* prefix)
//! - RoPE positional encoding
//!
//! Models: Aquila-7B, Aquila2-7B, Aquila2-34B

use crate::ModelWeights;

/// Weight names for the full Aquila model
pub struct AquilaWeightNames {
    /// Token embedding weight name
    pub token_embeddings: String,

    /// Weight names for each layer
    pub layers: Vec<AquilaLayerWeightNames>,

    /// Final norm weight name
    pub final_norm: String,

    /// LM head weight name
    pub lm_head: String,
}

/// Weight names for a single Aquila layer
#[derive(Clone)]
pub struct AquilaLayerWeightNames {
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

impl AquilaWeightNames {
    /// Create weight names for Aquila model
    ///
    /// Aquila uses GPT-style naming convention:
    /// - transformer.wte.weight (token embeddings)
    /// - transformer.h.{i}.input_layernorm.weight
    /// - transformer.h.{i}.self_attn.{q,k,v,o}_proj.weight
    /// - transformer.h.{i}.post_attention_layernorm.weight
    /// - transformer.h.{i}.mlp.{gate,up,down}_proj.weight
    /// - transformer.ln_f.weight
    /// - lm_head.weight
    pub fn new(num_layers: usize) -> Self {
        let mut layers = Vec::with_capacity(num_layers);
        for layer_idx in 0..num_layers {
            layers.push(AquilaLayerWeightNames {
                attn_norm: format!("transformer.h.{}.input_layernorm.weight", layer_idx),
                q_proj: format!("transformer.h.{}.self_attn.q_proj.weight", layer_idx),
                k_proj: format!("transformer.h.{}.self_attn.k_proj.weight", layer_idx),
                v_proj: format!("transformer.h.{}.self_attn.v_proj.weight", layer_idx),
                o_proj: format!("transformer.h.{}.self_attn.o_proj.weight", layer_idx),
                mlp_norm: format!(
                    "transformer.h.{}.post_attention_layernorm.weight",
                    layer_idx
                ),
                gate_proj: format!("transformer.h.{}.mlp.gate_proj.weight", layer_idx),
                up_proj: format!("transformer.h.{}.mlp.up_proj.weight", layer_idx),
                down_proj: format!("transformer.h.{}.mlp.down_proj.weight", layer_idx),
            });
        }

        Self {
            token_embeddings: "transformer.wte.weight".to_string(),
            layers,
            final_norm: "transformer.ln_f.weight".to_string(),
            lm_head: "lm_head.weight".to_string(),
        }
    }

    /// Aquila-7B (32 layers)
    pub fn aquila_7b() -> Self {
        Self::new(32)
    }

    /// Aquila2-7B (32 layers)
    pub fn aquila2_7b() -> Self {
        Self::new(32)
    }

    /// Aquila2-34B (60 layers)
    pub fn aquila2_34b() -> Self {
        Self::new(60)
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
    fn test_weight_names() {
        let names = AquilaWeightNames::new(2);

        assert_eq!(names.token_embeddings, "transformer.wte.weight");
        assert_eq!(names.layers.len(), 2);
        assert_eq!(
            names.layers[0].q_proj,
            "transformer.h.0.self_attn.q_proj.weight"
        );
        assert_eq!(
            names.layers[1].gate_proj,
            "transformer.h.1.mlp.gate_proj.weight"
        );
        assert_eq!(names.final_norm, "transformer.ln_f.weight");
        assert_eq!(names.lm_head, "lm_head.weight");
    }

    #[test]
    fn test_aquila_7b_layer_count() {
        let names = AquilaWeightNames::aquila_7b();
        assert_eq!(names.layers.len(), 32);
    }

    #[test]
    fn test_aquila2_34b_layer_count() {
        let names = AquilaWeightNames::aquila2_34b();
        assert_eq!(names.layers.len(), 60);
    }

    #[test]
    fn test_all_names_count() {
        let names = AquilaWeightNames::aquila_7b();
        let all = names.all_names();

        // token_emb + (9 per layer * 32) + final_norm + lm_head = 1 + 288 + 1 + 1 = 291
        assert_eq!(all.len(), 291);
    }
}
