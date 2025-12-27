//! Phi-3 weight loading utilities
//!
//! Phi-3 uses fused projections:
//! - qkv_proj.weight: Combined Q, K, V projection
//! - gate_up_proj.weight: Combined gate and up projection for SwiGLU
//!
//! This is different from LLaMA which has separate projections.

use crate::ModelWeights;

/// Get weight names for the full Phi-3 model
pub struct PhiWeightNames {
    /// Token embedding weight name
    pub token_embeddings: String,

    /// Weight names for each layer
    pub layers: Vec<PhiLayerWeightNames>,

    /// Final norm weight name
    pub final_norm: String,

    /// LM head weight name
    pub lm_head: String,
}

/// Weight names for a single Phi-3 layer
///
/// Note: Phi-3 uses fused projections for efficiency:
/// - qkv_proj combines Q, K, V (shape: [3*hidden, hidden])
/// - gate_up_proj combines gate and up (shape: [2*intermediate, hidden])
#[derive(Clone)]
pub struct PhiLayerWeightNames {
    pub attn_norm: String,
    /// Fused Q, K, V projection
    pub qkv_proj: String,
    pub o_proj: String,
    pub mlp_norm: String,
    /// Fused gate and up projection for SwiGLU
    pub gate_up_proj: String,
    pub down_proj: String,
}

impl PhiWeightNames {
    /// Create weight names for Phi-3 model
    ///
    /// HuggingFace naming convention for Phi-3:
    /// - model.embed_tokens.weight
    /// - model.layers.{i}.input_layernorm.weight
    /// - model.layers.{i}.self_attn.qkv_proj.weight (fused QKV)
    /// - model.layers.{i}.self_attn.o_proj.weight
    /// - model.layers.{i}.post_attention_layernorm.weight
    /// - model.layers.{i}.mlp.gate_up_proj.weight (fused gate+up)
    /// - model.layers.{i}.mlp.down_proj.weight
    /// - model.norm.weight
    /// - lm_head.weight
    pub fn new(num_layers: usize) -> Self {
        let mut layers = Vec::with_capacity(num_layers);
        for layer_idx in 0..num_layers {
            layers.push(PhiLayerWeightNames {
                attn_norm: format!("model.layers.{}.input_layernorm.weight", layer_idx),
                qkv_proj: format!("model.layers.{}.self_attn.qkv_proj.weight", layer_idx),
                o_proj: format!("model.layers.{}.self_attn.o_proj.weight", layer_idx),
                mlp_norm: format!(
                    "model.layers.{}.post_attention_layernorm.weight",
                    layer_idx
                ),
                gate_up_proj: format!("model.layers.{}.mlp.gate_up_proj.weight", layer_idx),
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
            names.push(layer.qkv_proj.as_str());
            names.push(layer.o_proj.as_str());
            names.push(layer.mlp_norm.as_str());
            names.push(layer.gate_up_proj.as_str());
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
        let names = PhiWeightNames::new(2);

        assert_eq!(names.token_embeddings, "model.embed_tokens.weight");
        assert_eq!(names.layers.len(), 2);
        assert_eq!(
            names.layers[0].qkv_proj,
            "model.layers.0.self_attn.qkv_proj.weight"
        );
        assert_eq!(
            names.layers[0].gate_up_proj,
            "model.layers.0.mlp.gate_up_proj.weight"
        );
        assert_eq!(
            names.layers[1].o_proj,
            "model.layers.1.self_attn.o_proj.weight"
        );
        assert_eq!(names.final_norm, "model.norm.weight");
        assert_eq!(names.lm_head, "lm_head.weight");
    }

    #[test]
    fn test_all_names_count() {
        let names = PhiWeightNames::new(32);
        let all = names.all_names();

        // token_emb + (6 per layer * 32) + final_norm + lm_head = 1 + 192 + 1 + 1 = 195
        // Per layer: attn_norm + qkv_proj + o_proj + mlp_norm + gate_up_proj + down_proj = 6
        assert_eq!(all.len(), 195);
    }

    #[test]
    fn test_phi3_mini_names_count() {
        // Phi-3 Mini has 32 layers
        let names = PhiWeightNames::new(32);
        let all = names.all_names();

        assert_eq!(all.len(), 195);
    }
}
