//! Baichuan weight loading utilities
//!
//! Baichuan is a Chinese-English bilingual LLM series:
//! - Baichuan-1: RoPE positional encoding (like LLaMA)
//! - Baichuan-2: ALiBi positional encoding (like BLOOM)
//!
//! Models: Baichuan-7B, Baichuan-13B, Baichuan2-7B, Baichuan2-13B

use crate::ModelWeights;

/// Weight names for the full Baichuan model
pub struct BaichuanWeightNames {
    /// Token embedding weight name
    pub token_embeddings: String,

    /// Weight names for each layer
    pub layers: Vec<BaichuanLayerWeightNames>,

    /// Final norm weight name
    pub final_norm: String,

    /// LM head weight name
    pub lm_head: String,
}

/// Weight names for a single Baichuan layer
#[derive(Clone)]
pub struct BaichuanLayerWeightNames {
    pub attn_norm: String,
    /// W_pack for Baichuan-2 (fused QKV) or separate q,k,v for Baichuan-1
    pub w_pack: Option<String>,
    pub q_proj: Option<String>,
    pub k_proj: Option<String>,
    pub v_proj: Option<String>,
    pub o_proj: String,
    pub mlp_norm: String,
    pub gate_proj: String,
    pub up_proj: String,
    pub down_proj: String,
}

impl BaichuanWeightNames {
    /// Create weight names for Baichuan-1 model (separate Q/K/V)
    ///
    /// Uses LLaMA-style naming:
    /// - model.embed_tokens.weight
    /// - model.layers.{i}.input_layernorm.weight
    /// - model.layers.{i}.self_attn.{q,k,v,o}_proj.weight
    /// - model.layers.{i}.post_attention_layernorm.weight
    /// - model.layers.{i}.mlp.{gate,up,down}_proj.weight
    /// - model.norm.weight
    /// - lm_head.weight
    pub fn baichuan_1(num_layers: usize) -> Self {
        let mut layers = Vec::with_capacity(num_layers);
        for layer_idx in 0..num_layers {
            layers.push(BaichuanLayerWeightNames {
                attn_norm: format!("model.layers.{}.input_layernorm.weight", layer_idx),
                w_pack: None,
                q_proj: Some(format!(
                    "model.layers.{}.self_attn.q_proj.weight",
                    layer_idx
                )),
                k_proj: Some(format!(
                    "model.layers.{}.self_attn.k_proj.weight",
                    layer_idx
                )),
                v_proj: Some(format!(
                    "model.layers.{}.self_attn.v_proj.weight",
                    layer_idx
                )),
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
            lm_head: "lm_head.weight".to_string(),
        }
    }

    /// Create weight names for Baichuan-2 model (fused W_pack)
    ///
    /// Uses fused QKV projection:
    /// - model.layers.{i}.self_attn.W_pack.weight (fused Q, K, V)
    pub fn baichuan_2(num_layers: usize) -> Self {
        let mut layers = Vec::with_capacity(num_layers);
        for layer_idx in 0..num_layers {
            layers.push(BaichuanLayerWeightNames {
                attn_norm: format!("model.layers.{}.input_layernorm.weight", layer_idx),
                w_pack: Some(format!(
                    "model.layers.{}.self_attn.W_pack.weight",
                    layer_idx
                )),
                q_proj: None,
                k_proj: None,
                v_proj: None,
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
            lm_head: "lm_head.weight".to_string(),
        }
    }

    /// Baichuan-7B (32 layers, RoPE)
    pub fn baichuan_7b() -> Self {
        Self::baichuan_1(32)
    }

    /// Baichuan-13B (40 layers, RoPE)
    pub fn baichuan_13b() -> Self {
        Self::baichuan_1(40)
    }

    /// Baichuan2-7B (32 layers, ALiBi, W_pack)
    pub fn baichuan2_7b() -> Self {
        Self::baichuan_2(32)
    }

    /// Baichuan2-13B (40 layers, ALiBi, W_pack)
    pub fn baichuan2_13b() -> Self {
        Self::baichuan_2(40)
    }

    /// Check if this model uses fused W_pack
    pub fn uses_w_pack(&self) -> bool {
        self.layers.first().map_or(false, |l| l.w_pack.is_some())
    }

    /// Get all weight names in order
    pub fn all_names(&self) -> Vec<&str> {
        let mut names = Vec::new();

        names.push(self.token_embeddings.as_str());

        for layer in &self.layers {
            names.push(layer.attn_norm.as_str());

            if let Some(ref w) = layer.w_pack {
                names.push(w.as_str());
            }
            if let Some(ref q) = layer.q_proj {
                names.push(q.as_str());
            }
            if let Some(ref k) = layer.k_proj {
                names.push(k.as_str());
            }
            if let Some(ref v) = layer.v_proj {
                names.push(v.as_str());
            }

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
    fn test_baichuan_1_weight_names() {
        let names = BaichuanWeightNames::baichuan_7b();

        assert_eq!(names.token_embeddings, "model.embed_tokens.weight");
        assert!(!names.uses_w_pack());
        assert!(names.layers[0].q_proj.is_some());
        assert!(names.layers[0].w_pack.is_none());
    }

    #[test]
    fn test_baichuan_2_weight_names() {
        let names = BaichuanWeightNames::baichuan2_7b();

        assert!(names.uses_w_pack());
        assert!(names.layers[0].w_pack.is_some());
        assert!(names.layers[0].q_proj.is_none());
        assert_eq!(
            names.layers[0].w_pack.as_ref().unwrap(),
            "model.layers.0.self_attn.W_pack.weight"
        );
    }

    #[test]
    fn test_baichuan_13b_layer_count() {
        let names = BaichuanWeightNames::baichuan_13b();
        assert_eq!(names.layers.len(), 40);
    }

    #[test]
    fn test_all_names_count_baichuan1() {
        let names = BaichuanWeightNames::baichuan_7b();
        let all = names.all_names();

        // token_emb + (9 per layer * 32) + final_norm + lm_head = 291
        assert_eq!(all.len(), 291);
    }

    #[test]
    fn test_all_names_count_baichuan2() {
        let names = BaichuanWeightNames::baichuan2_7b();
        let all = names.all_names();

        // token_emb + (7 per layer * 32) + final_norm + lm_head = 227
        // (7 because W_pack replaces q,k,v)
        assert_eq!(all.len(), 227);
    }
}
