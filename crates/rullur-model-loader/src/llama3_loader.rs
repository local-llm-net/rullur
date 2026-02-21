//! Llama 3 weight loading utilities
//!
//! Llama 3 is Meta's third-generation LLaMA with:
//! - Extended vocabulary (128K tokens)
//! - Higher RoPE theta (500K)
//! - Same architecture as LLaMA 2
//!
//! Weight naming follows the standard HuggingFace LLaMA convention.

use crate::ModelWeights;

/// Weight names for the full Llama 3 model
pub struct Llama3WeightNames {
    /// Token embedding weight name
    pub token_embeddings: String,

    /// Weight names for each layer
    pub layers: Vec<Llama3LayerWeightNames>,

    /// Final norm weight name
    pub final_norm: String,

    /// LM head weight name
    pub lm_head: String,
}

/// Weight names for a single Llama 3 layer
#[derive(Clone)]
pub struct Llama3LayerWeightNames {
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

impl Llama3WeightNames {
    /// Create weight names for Llama 3 model
    ///
    /// Llama 3 uses identical naming convention as LLaMA 2:
    /// - model.embed_tokens.weight
    /// - model.layers.{i}.input_layernorm.weight
    /// - model.layers.{i}.self_attn.{q,k,v,o}_proj.weight
    /// - model.layers.{i}.post_attention_layernorm.weight
    /// - model.layers.{i}.mlp.{gate,up,down}_proj.weight
    /// - model.norm.weight
    /// - lm_head.weight
    pub fn new(num_layers: usize) -> Self {
        let mut layers = Vec::with_capacity(num_layers);
        for layer_idx in 0..num_layers {
            layers.push(Llama3LayerWeightNames {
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
            lm_head: "lm_head.weight".to_string(),
        }
    }

    /// Llama 3 8B (32 layers)
    pub fn llama3_8b() -> Self {
        Self::new(32)
    }

    /// Llama 3 70B (80 layers)
    pub fn llama3_70b() -> Self {
        Self::new(80)
    }

    /// Llama 3.1 8B (32 layers)
    pub fn llama3_1_8b() -> Self {
        Self::new(32)
    }

    /// Llama 3.1 70B (80 layers)
    pub fn llama3_1_70b() -> Self {
        Self::new(80)
    }

    /// Llama 3.1 405B (126 layers)
    pub fn llama3_1_405b() -> Self {
        Self::new(126)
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
        let names = Llama3WeightNames::new(2);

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
        assert_eq!(names.lm_head, "lm_head.weight");
    }

    #[test]
    fn test_llama3_8b_layer_count() {
        let names = Llama3WeightNames::llama3_8b();
        assert_eq!(names.layers.len(), 32);
    }

    #[test]
    fn test_llama3_70b_layer_count() {
        let names = Llama3WeightNames::llama3_70b();
        assert_eq!(names.layers.len(), 80);
    }

    #[test]
    fn test_llama3_1_405b_layer_count() {
        let names = Llama3WeightNames::llama3_1_405b();
        assert_eq!(names.layers.len(), 126);
    }

    #[test]
    fn test_all_names_count() {
        let names = Llama3WeightNames::llama3_8b();
        let all = names.all_names();

        // token_emb + (9 per layer * 32) + final_norm + lm_head = 1 + 288 + 1 + 1 = 291
        assert_eq!(all.len(), 291);
    }
}
