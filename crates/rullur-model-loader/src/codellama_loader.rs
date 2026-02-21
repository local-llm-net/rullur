//! CodeLlama weight loading utilities
//!
//! CodeLlama is a code-specialized variant of LLaMA with:
//! - Extended context length (16K)
//! - High RoPE theta (1M)
//! - Infilling capability
//! - Slightly extended vocabulary (32016 vs 32000)
//!
//! Weight naming follows the same HuggingFace LLaMA convention.

use crate::ModelWeights;

/// Weight names for the full CodeLlama model
pub struct CodeLlamaWeightNames {
    /// Token embedding weight name
    pub token_embeddings: String,

    /// Weight names for each layer
    pub layers: Vec<CodeLlamaLayerWeightNames>,

    /// Final norm weight name
    pub final_norm: String,

    /// LM head weight name
    pub lm_head: String,
}

/// Weight names for a single CodeLlama layer
#[derive(Clone)]
pub struct CodeLlamaLayerWeightNames {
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

impl CodeLlamaWeightNames {
    /// Create weight names for CodeLlama model
    ///
    /// CodeLlama uses identical naming convention as LLaMA:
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
            layers.push(CodeLlamaLayerWeightNames {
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
        let names = CodeLlamaWeightNames::new(2);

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
    fn test_all_names_count() {
        let names = CodeLlamaWeightNames::new(32);
        let all = names.all_names();

        // token_emb + (9 per layer * 32) + final_norm + lm_head = 1 + 288 + 1 + 1 = 291
        assert_eq!(all.len(), 291);
    }

    #[test]
    fn test_codellama_7b_layer_count() {
        // CodeLlama-7B has 32 layers
        let names = CodeLlamaWeightNames::new(32);
        assert_eq!(names.layers.len(), 32);
    }

    #[test]
    fn test_codellama_13b_layer_count() {
        // CodeLlama-13B has 40 layers
        let names = CodeLlamaWeightNames::new(40);
        assert_eq!(names.layers.len(), 40);
    }

    #[test]
    fn test_codellama_34b_layer_count() {
        // CodeLlama-34B has 48 layers
        let names = CodeLlamaWeightNames::new(48);
        assert_eq!(names.layers.len(), 48);
    }
}
