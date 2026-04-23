//! Qwen-2.5 weight loading utilities
//!
//! Qwen-2.5 features:
//! - SwiGLU activation
//! - GQA with extended RoPE theta (1M)
//! - RMSNorm
//! - Tied embedding weights (no bias)
//! - Optional MoE (Qwen-2.5-MoE)

use crate::ModelWeights;

/// Get weight names for the full Qwen-2.5 model
pub struct Qwen25WeightNames {
    /// Token embedding weight name
    pub token_embeddings: String,

    /// Weight names for each layer
    pub layers: Vec<Qwen25LayerWeightNames>,

    /// Final norm weight name
    pub final_norm: String,

    /// LM head weight name (None if tied to embed_tokens)
    pub lm_head: Option<String>,

    /// Whether lm_head is tied to embed_tokens
    pub tied_weights: bool,

    /// Number of experts per layer (0 for dense models)
    pub num_experts: usize,
}

/// Weight names for a single Qwen-2.5 layer
#[derive(Clone)]
pub struct Qwen25LayerWeightNames {
    pub input_norm: String,
    pub post_attn_norm: String,
    pub q_proj: String,
    pub k_proj: String,
    pub v_proj: String,
    pub o_proj: String,
    pub gate_proj: String,
    pub up_proj: String,
    pub down_proj: String,
    pub router: Option<String>,
    pub experts: Vec<Qwen25ExpertWeightNames>,
}

/// Weight names for a single MoE expert
#[derive(Clone)]
pub struct Qwen25ExpertWeightNames {
    pub gate_proj: String,
    pub up_proj: String,
    pub down_proj: String,
}

impl Qwen25WeightNames {
    /// Create weight names for Qwen-2.5 model
    ///
    /// HuggingFace naming convention for Qwen-2.5:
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
    /// - model.layers.{i}.mlp.gate.weight (router, MoE only)
    /// - model.layers.{i}.mlp.experts.{j}.gate_proj.weight (MoE only)
    /// - model.layers.{i}.mlp.experts.{j}.up_proj.weight (MoE only)
    /// - model.layers.{i}.mlp.experts.{j}.down_proj.weight (MoE only)
    /// - model.norm.weight
    /// - lm_head.weight (may be absent if tied)
    pub fn new(num_layers: usize, tied_weights: bool, num_experts: usize) -> Self {
        let mut layers = Vec::with_capacity(num_layers);
        for layer_idx in 0..num_layers {
            let (router, experts) = if num_experts > 0 {
                let mut expert_weights = Vec::with_capacity(num_experts);
                for expert_idx in 0..num_experts {
                    expert_weights.push(Qwen25ExpertWeightNames {
                        gate_proj: format!(
                            "model.layers.{}.mlp.experts.{}.gate_proj.weight",
                            layer_idx, expert_idx
                        ),
                        up_proj: format!(
                            "model.layers.{}.mlp.experts.{}.up_proj.weight",
                            layer_idx, expert_idx
                        ),
                        down_proj: format!(
                            "model.layers.{}.mlp.experts.{}.down_proj.weight",
                            layer_idx, expert_idx
                        ),
                    });
                }
                (
                    Some(format!("model.layers.{}.mlp.gate.weight", layer_idx)),
                    expert_weights,
                )
            } else {
                (None, Vec::new())
            };

            layers.push(Qwen25LayerWeightNames {
                input_norm: format!("model.layers.{}.input_layernorm.weight", layer_idx),
                post_attn_norm: format!(
                    "model.layers.{}.post_attention_layernorm.weight",
                    layer_idx
                ),
                q_proj: format!("model.layers.{}.self_attn.q_proj.weight", layer_idx),
                k_proj: format!("model.layers.{}.self_attn.k_proj.weight", layer_idx),
                v_proj: format!("model.layers.{}.self_attn.v_proj.weight", layer_idx),
                o_proj: format!("model.layers.{}.self_attn.o_proj.weight", layer_idx),
                gate_proj: format!("model.layers.{}.mlp.gate_proj.weight", layer_idx),
                up_proj: format!("model.layers.{}.mlp.up_proj.weight", layer_idx),
                down_proj: format!("model.layers.{}.mlp.down_proj.weight", layer_idx),
                router,
                experts,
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
            num_experts,
        }
    }

    /// Get all weight names in order
    pub fn all_names(&self) -> Vec<&str> {
        let mut names = Vec::new();

        names.push(self.token_embeddings.as_str());

        for layer in &self.layers {
            names.push(layer.input_norm.as_str());
            names.push(layer.q_proj.as_str());
            names.push(layer.k_proj.as_str());
            names.push(layer.v_proj.as_str());
            names.push(layer.o_proj.as_str());
            names.push(layer.post_attn_norm.as_str());
            if let Some(ref router) = layer.router {
                names.push(router.as_str());
                for expert in &layer.experts {
                    names.push(expert.gate_proj.as_str());
                    names.push(expert.up_proj.as_str());
                    names.push(expert.down_proj.as_str());
                }
            } else {
                names.push(layer.gate_proj.as_str());
                names.push(layer.up_proj.as_str());
                names.push(layer.down_proj.as_str());
            }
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
    fn test_weight_names_dense() {
        let names = Qwen25WeightNames::new(2, false, 0);

        assert_eq!(names.token_embeddings, "model.embed_tokens.weight");
        assert_eq!(names.layers.len(), 2);
        assert_eq!(
            names.layers[0].q_proj,
            "model.layers.0.self_attn.q_proj.weight"
        );
        assert!(names.layers[0].router.is_none());
        assert_eq!(names.final_norm, "model.norm.weight");
        assert_eq!(names.lm_head, Some("lm_head.weight".to_string()));
        assert!(!names.tied_weights);
    }

    #[test]
    fn test_weight_names_tied() {
        let names = Qwen25WeightNames::new(2, true, 0);
        assert!(names.lm_head.is_none());
        assert!(names.tied_weights);
    }

    #[test]
    fn test_weight_names_moe() {
        let names = Qwen25WeightNames::new(1, false, 4);

        assert!(names.layers[0].router.is_some());
        assert_eq!(
            names.layers[0].router,
            Some("model.layers.0.mlp.gate.weight".to_string())
        );
        assert_eq!(names.layers[0].experts.len(), 4);
        assert_eq!(
            names.layers[0].experts[0].gate_proj,
            "model.layers.0.mlp.experts.0.gate_proj.weight"
        );
    }

    #[test]
    fn test_all_names_count_dense() {
        let names = Qwen25WeightNames::new(28, false, 0);
        let all = names.all_names();

        // token_emb + (9 per layer * 28) + final_norm + lm_head = 1 + 252 + 1 + 1 = 255
        assert_eq!(all.len(), 255);
    }

    #[test]
    fn test_all_names_count_tied() {
        let names = Qwen25WeightNames::new(28, true, 0);
        let all = names.all_names();

        // token_emb + (9 per layer * 28) + final_norm = 1 + 252 + 1 = 254
        assert_eq!(all.len(), 254);
    }

    #[test]
    fn test_all_names_count_moe() {
        let names = Qwen25WeightNames::new(28, false, 64);
        let all = names.all_names();

        // Per layer: 6 attn + 1 router + 64*3 expert + 3 dense? Wait, no dense when MoE.
        // Actually per layer MoE: input_norm + q + k + v + o + post_attn_norm + router + 64*(gate+up+down)
        // = 7 + 192 = 199
        // Total: 1 + 199*28 + 1 + 1 = 1 + 5572 + 2 = 5575
        assert_eq!(all.len(), 5575);
    }
}
