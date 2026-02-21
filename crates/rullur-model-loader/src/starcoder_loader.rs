//! StarCoder weight loading utilities
//!
//! StarCoder is BigCode's code generation model featuring:
//! - Multi-Query Attention (MQA) - 1 KV head
//! - GELU activation (not SwiGLU)
//! - Fill-in-the-middle (FIM) capability
//! - Trained on permissively licensed code
//!
//! Models: StarCoder (15.5B), StarCoderBase (15.5B), StarCoder2 (3B, 7B, 15B)

use crate::ModelWeights;

/// Weight names for the full StarCoder model
pub struct StarCoderWeightNames {
    /// Token embedding weight name
    pub token_embeddings: String,

    /// Position embedding weight name
    pub position_embeddings: String,

    /// Weight names for each layer
    pub layers: Vec<StarCoderLayerWeightNames>,

    /// Final layer norm weight name
    pub final_norm: String,

    /// Final layer norm bias name
    pub final_norm_bias: String,

    /// LM head weight name
    pub lm_head: String,
}

/// Weight names for a single StarCoder layer
#[derive(Clone)]
pub struct StarCoderLayerWeightNames {
    pub ln_1: String,
    pub ln_1_bias: String,
    pub c_attn: String, // Fused QKV
    pub c_attn_bias: String,
    pub c_proj: String,
    pub c_proj_bias: String,
    pub ln_2: String,
    pub ln_2_bias: String,
    pub c_fc: String,
    pub c_fc_bias: String,
    pub c_proj_mlp: String,
    pub c_proj_mlp_bias: String,
}

impl StarCoderWeightNames {
    /// Create weight names for StarCoder model (HuggingFace-style)
    ///
    /// Uses GPT-2 style naming:
    /// - transformer.wte.weight
    /// - transformer.wpe.weight
    /// - transformer.h.{i}.ln_1.weight
    /// - transformer.h.{i}.attn.c_attn.weight (fused QKV for MQA)
    /// - transformer.h.{i}.attn.c_proj.weight
    /// - transformer.h.{i}.ln_2.weight
    /// - transformer.h.{i}.mlp.c_fc.weight
    /// - transformer.h.{i}.mlp.c_proj.weight
    /// - transformer.ln_f.weight
    /// - lm_head.weight
    pub fn new(num_layers: usize) -> Self {
        let mut layers = Vec::with_capacity(num_layers);
        for layer_idx in 0..num_layers {
            layers.push(StarCoderLayerWeightNames {
                ln_1: format!("transformer.h.{}.ln_1.weight", layer_idx),
                ln_1_bias: format!("transformer.h.{}.ln_1.bias", layer_idx),
                c_attn: format!("transformer.h.{}.attn.c_attn.weight", layer_idx),
                c_attn_bias: format!("transformer.h.{}.attn.c_attn.bias", layer_idx),
                c_proj: format!("transformer.h.{}.attn.c_proj.weight", layer_idx),
                c_proj_bias: format!("transformer.h.{}.attn.c_proj.bias", layer_idx),
                ln_2: format!("transformer.h.{}.ln_2.weight", layer_idx),
                ln_2_bias: format!("transformer.h.{}.ln_2.bias", layer_idx),
                c_fc: format!("transformer.h.{}.mlp.c_fc.weight", layer_idx),
                c_fc_bias: format!("transformer.h.{}.mlp.c_fc.bias", layer_idx),
                c_proj_mlp: format!("transformer.h.{}.mlp.c_proj.weight", layer_idx),
                c_proj_mlp_bias: format!("transformer.h.{}.mlp.c_proj.bias", layer_idx),
            });
        }

        Self {
            token_embeddings: "transformer.wte.weight".to_string(),
            position_embeddings: "transformer.wpe.weight".to_string(),
            layers,
            final_norm: "transformer.ln_f.weight".to_string(),
            final_norm_bias: "transformer.ln_f.bias".to_string(),
            lm_head: "lm_head.weight".to_string(),
        }
    }

    /// StarCoder (40 layers, 15.5B params)
    pub fn starcoder() -> Self {
        Self::new(40)
    }

    /// StarCoder2-3B (30 layers)
    pub fn starcoder2_3b() -> Self {
        Self::new(30)
    }

    /// StarCoder2-7B (32 layers)
    pub fn starcoder2_7b() -> Self {
        Self::new(32)
    }

    /// StarCoder2-15B (40 layers)
    pub fn starcoder2_15b() -> Self {
        Self::new(40)
    }

    /// Get all weight names in order
    pub fn all_names(&self) -> Vec<&str> {
        let mut names = Vec::new();

        names.push(self.token_embeddings.as_str());
        names.push(self.position_embeddings.as_str());

        for layer in &self.layers {
            names.push(layer.ln_1.as_str());
            names.push(layer.ln_1_bias.as_str());
            names.push(layer.c_attn.as_str());
            names.push(layer.c_attn_bias.as_str());
            names.push(layer.c_proj.as_str());
            names.push(layer.c_proj_bias.as_str());
            names.push(layer.ln_2.as_str());
            names.push(layer.ln_2_bias.as_str());
            names.push(layer.c_fc.as_str());
            names.push(layer.c_fc_bias.as_str());
            names.push(layer.c_proj_mlp.as_str());
            names.push(layer.c_proj_mlp_bias.as_str());
        }

        names.push(self.final_norm.as_str());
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
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_weight_names() {
        let names = StarCoderWeightNames::new(2);

        assert_eq!(names.token_embeddings, "transformer.wte.weight");
        assert_eq!(names.position_embeddings, "transformer.wpe.weight");
        assert_eq!(names.layers.len(), 2);
        assert_eq!(names.layers[0].c_attn, "transformer.h.0.attn.c_attn.weight");
        assert_eq!(names.layers[1].c_fc, "transformer.h.1.mlp.c_fc.weight");
        assert_eq!(names.final_norm, "transformer.ln_f.weight");
        assert_eq!(names.lm_head, "lm_head.weight");
    }

    #[test]
    fn test_starcoder_layer_count() {
        let names = StarCoderWeightNames::starcoder();
        assert_eq!(names.layers.len(), 40);
    }

    #[test]
    fn test_starcoder2_7b_layer_count() {
        let names = StarCoderWeightNames::starcoder2_7b();
        assert_eq!(names.layers.len(), 32);
    }

    #[test]
    fn test_all_names_count() {
        let names = StarCoderWeightNames::starcoder();
        let all = names.all_names();

        // token_emb + pos_emb + (12 per layer * 40) + final_norm + final_bias + lm_head = 485
        assert_eq!(all.len(), 485);
    }
}
