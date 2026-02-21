//! GPT-J weight loading utilities
//!
//! GPT-J is EleutherAI's 6B parameter model featuring:
//! - Parallel attention and MLP computation
//! - Rotary position embedding on 25% of head dimensions
//! - No biases in attention/MLP (except output projection)
//!
//! Models: GPT-J-6B

use crate::ModelWeights;

/// Weight names for the full GPT-J model
pub struct GptJWeightNames {
    /// Token embedding weight name
    pub token_embeddings: String,

    /// Weight names for each layer
    pub layers: Vec<GptJLayerWeightNames>,

    /// Final layer norm weight name
    pub final_norm: String,

    /// Final layer norm bias name (optional)
    pub final_norm_bias: Option<String>,

    /// LM head weight name
    pub lm_head: String,
}

/// Weight names for a single GPT-J layer
#[derive(Clone)]
pub struct GptJLayerWeightNames {
    pub ln_1: String,
    pub ln_1_bias: Option<String>,
    pub q_proj: String,
    pub k_proj: String,
    pub v_proj: String,
    pub out_proj: String,
    pub fc_in: String,
    pub fc_out: String,
}

impl GptJWeightNames {
    /// Create weight names for GPT-J model (HuggingFace-style)
    ///
    /// Uses naming pattern:
    /// - transformer.wte.weight
    /// - transformer.h.{i}.ln_1.weight
    /// - transformer.h.{i}.attn.q_proj.weight
    /// - transformer.h.{i}.attn.k_proj.weight
    /// - transformer.h.{i}.attn.v_proj.weight
    /// - transformer.h.{i}.attn.out_proj.weight
    /// - transformer.h.{i}.mlp.fc_in.weight
    /// - transformer.h.{i}.mlp.fc_out.weight
    /// - transformer.ln_f.weight
    /// - lm_head.weight
    pub fn new(num_layers: usize) -> Self {
        let mut layers = Vec::with_capacity(num_layers);
        for layer_idx in 0..num_layers {
            layers.push(GptJLayerWeightNames {
                ln_1: format!("transformer.h.{}.ln_1.weight", layer_idx),
                ln_1_bias: Some(format!("transformer.h.{}.ln_1.bias", layer_idx)),
                q_proj: format!("transformer.h.{}.attn.q_proj.weight", layer_idx),
                k_proj: format!("transformer.h.{}.attn.k_proj.weight", layer_idx),
                v_proj: format!("transformer.h.{}.attn.v_proj.weight", layer_idx),
                out_proj: format!("transformer.h.{}.attn.out_proj.weight", layer_idx),
                fc_in: format!("transformer.h.{}.mlp.fc_in.weight", layer_idx),
                fc_out: format!("transformer.h.{}.mlp.fc_out.weight", layer_idx),
            });
        }

        Self {
            token_embeddings: "transformer.wte.weight".to_string(),
            layers,
            final_norm: "transformer.ln_f.weight".to_string(),
            final_norm_bias: Some("transformer.ln_f.bias".to_string()),
            lm_head: "lm_head.weight".to_string(),
        }
    }

    /// GPT-J-6B (28 layers)
    pub fn gptj_6b() -> Self {
        Self::new(28)
    }

    /// Get all weight names in order
    pub fn all_names(&self) -> Vec<&str> {
        let mut names = Vec::new();

        names.push(self.token_embeddings.as_str());

        for layer in &self.layers {
            names.push(layer.ln_1.as_str());
            if let Some(ref bias) = layer.ln_1_bias {
                names.push(bias.as_str());
            }
            names.push(layer.q_proj.as_str());
            names.push(layer.k_proj.as_str());
            names.push(layer.v_proj.as_str());
            names.push(layer.out_proj.as_str());
            names.push(layer.fc_in.as_str());
            names.push(layer.fc_out.as_str());
        }

        names.push(self.final_norm.as_str());
        if let Some(ref bias) = self.final_norm_bias {
            names.push(bias.as_str());
        }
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
        let names = GptJWeightNames::new(2);

        assert_eq!(names.token_embeddings, "transformer.wte.weight");
        assert_eq!(names.layers.len(), 2);
        assert_eq!(names.layers[0].q_proj, "transformer.h.0.attn.q_proj.weight");
        assert_eq!(names.layers[1].fc_in, "transformer.h.1.mlp.fc_in.weight");
        assert_eq!(names.final_norm, "transformer.ln_f.weight");
        assert_eq!(names.lm_head, "lm_head.weight");
    }

    #[test]
    fn test_gptj_6b_layer_count() {
        let names = GptJWeightNames::gptj_6b();
        assert_eq!(names.layers.len(), 28);
    }

    #[test]
    fn test_all_names_count() {
        let names = GptJWeightNames::gptj_6b();
        let all = names.all_names();

        // token_emb + (8 per layer * 28) + final_norm + final_bias + lm_head = 228
        assert_eq!(all.len(), 228);
    }
}
