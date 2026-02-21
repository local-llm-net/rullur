//! StableLM weight loading utilities
//!
//! StableLM is Stability AI's language model series featuring:
//! - Partial rotary position embedding (like GPT-NeoX)
//! - Parallel attention/MLP (some variants)
//! - Strong instruction-following capabilities
//!
//! Models: StableLM-3B, StableLM-7B, StableLM-2-1.6B, StableLM-Zephyr-3B

use crate::ModelWeights;

/// Weight names for the full StableLM model
pub struct StableLMWeightNames {
    /// Token embedding weight name
    pub token_embeddings: String,

    /// Weight names for each layer
    pub layers: Vec<StableLMLayerWeightNames>,

    /// Final norm weight name
    pub final_norm: String,

    /// LM head weight name
    pub lm_head: String,
}

/// Weight names for a single StableLM layer
#[derive(Clone)]
pub struct StableLMLayerWeightNames {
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

impl StableLMWeightNames {
    /// Create weight names for StableLM model (HuggingFace-style)
    ///
    /// Uses LLaMA-style naming:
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
            layers.push(StableLMLayerWeightNames {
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

    /// Create weight names for GPT-NeoX style StableLM (parallel attention/MLP)
    ///
    /// Uses GPT-NeoX naming:
    /// - gpt_neox.embed_in.weight
    /// - gpt_neox.layers.{i}.input_layernorm.{weight,bias}
    /// - gpt_neox.layers.{i}.attention.query_key_value.weight
    /// - gpt_neox.layers.{i}.attention.dense.weight
    /// - gpt_neox.layers.{i}.post_attention_layernorm.{weight,bias}
    /// - gpt_neox.layers.{i}.mlp.dense_h_to_4h.weight
    /// - gpt_neox.layers.{i}.mlp.dense_4h_to_h.weight
    /// - gpt_neox.final_layer_norm.{weight,bias}
    /// - embed_out.weight
    pub fn gpt_neox_style(num_layers: usize) -> Self {
        // For now, use standard naming. GPT-NeoX style would need a different struct.
        Self::new(num_layers)
    }

    /// StableLM-3B (32 layers)
    pub fn stablelm_3b() -> Self {
        Self::new(32)
    }

    /// StableLM-7B (32 layers, larger hidden)
    pub fn stablelm_7b() -> Self {
        Self::new(32)
    }

    /// StableLM-2 1.6B (24 layers)
    pub fn stablelm2_1_6b() -> Self {
        Self::new(24)
    }

    /// StableLM-Zephyr 3B (32 layers, instruction-tuned)
    pub fn stablelm_zephyr_3b() -> Self {
        Self::new(32)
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
        let names = StableLMWeightNames::new(2);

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
    fn test_stablelm_3b_layer_count() {
        let names = StableLMWeightNames::stablelm_3b();
        assert_eq!(names.layers.len(), 32);
    }

    #[test]
    fn test_stablelm2_1_6b_layer_count() {
        let names = StableLMWeightNames::stablelm2_1_6b();
        assert_eq!(names.layers.len(), 24);
    }

    #[test]
    fn test_all_names_count() {
        let names = StableLMWeightNames::stablelm_3b();
        let all = names.all_names();

        // token_emb + (9 per layer * 32) + final_norm + lm_head = 291
        assert_eq!(all.len(), 291);
    }
}
