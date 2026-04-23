//! Llama-4 weight loading utilities
//!
//! Llama-4 features:
//! - Mixture of Experts: 128 experts, 16 active per token
//! - Shared experts (1 always active)
//! - GQA with 8 KV heads
//! - Extended context (1M tokens) with RoPE scaling
//! - SwiGLU activation
//! - RMSNorm (pre-norm)

use crate::ModelWeights;

/// Get weight names for the full Llama-4 model
pub struct Llama4WeightNames {
    /// Token embedding weight name
    pub token_embeddings: String,

    /// Weight names for each layer
    pub layers: Vec<Llama4LayerWeightNames>,

    /// Final norm weight name
    pub final_norm: String,

    /// LM head weight name
    pub lm_head: String,
}

/// Weight names for a single Llama-4 layer
#[derive(Clone)]
pub struct Llama4LayerWeightNames {
    pub input_norm: String,
    pub q_proj: String,
    pub k_proj: String,
    pub v_proj: String,
    pub o_proj: String,
    pub post_attn_norm: String,
    pub router: String,
    pub shared_experts: Option<Llama4ExpertWeightNames>,
    pub experts: Vec<Llama4ExpertWeightNames>,
}

/// Weight names for a single expert
#[derive(Clone)]
pub struct Llama4ExpertWeightNames {
    pub gate_proj: String,
    pub up_proj: String,
    pub down_proj: String,
}

impl Llama4WeightNames {
    /// Create weight names for Llama-4 model
    ///
    /// HuggingFace naming convention for Llama-4:
    /// - model.embed_tokens.weight
    /// - model.layers.{i}.input_layernorm.weight
    /// - model.layers.{i}.self_attn.q_proj.weight
    /// - model.layers.{i}.self_attn.k_proj.weight
    /// - model.layers.{i}.self_attn.v_proj.weight
    /// - model.layers.{i}.self_attn.o_proj.weight
    /// - model.layers.{i}.post_attention_layernorm.weight
    /// - model.layers.{i}.feed_forward.router.weight
    /// - model.layers.{i}.feed_forward.shared_expert.gate_proj.weight (optional)
    /// - model.layers.{i}.feed_forward.shared_expert.up_proj.weight (optional)
    /// - model.layers.{i}.feed_forward.shared_expert.down_proj.weight (optional)
    /// - model.layers.{i}.feed_forward.experts.{j}.gate_proj.weight
    /// - model.layers.{i}.feed_forward.experts.{j}.up_proj.weight
    /// - model.layers.{i}.feed_forward.experts.{j}.down_proj.weight
    /// - model.norm.weight
    /// - lm_head.weight
    pub fn new(num_layers: usize, num_experts: usize, num_shared_experts: usize) -> Self {
        let mut layers = Vec::with_capacity(num_layers);
        for layer_idx in 0..num_layers {
            let shared_experts = if num_shared_experts > 0 {
                Some(Llama4ExpertWeightNames {
                    gate_proj: format!(
                        "model.layers.{}.feed_forward.shared_expert.gate_proj.weight",
                        layer_idx
                    ),
                    up_proj: format!(
                        "model.layers.{}.feed_forward.shared_expert.up_proj.weight",
                        layer_idx
                    ),
                    down_proj: format!(
                        "model.layers.{}.feed_forward.shared_expert.down_proj.weight",
                        layer_idx
                    ),
                })
            } else {
                None
            };

            let mut experts = Vec::with_capacity(num_experts);
            for expert_idx in 0..num_experts {
                experts.push(Llama4ExpertWeightNames {
                    gate_proj: format!(
                        "model.layers.{}.feed_forward.experts.{}.gate_proj.weight",
                        layer_idx, expert_idx
                    ),
                    up_proj: format!(
                        "model.layers.{}.feed_forward.experts.{}.up_proj.weight",
                        layer_idx, expert_idx
                    ),
                    down_proj: format!(
                        "model.layers.{}.feed_forward.experts.{}.down_proj.weight",
                        layer_idx, expert_idx
                    ),
                });
            }

            layers.push(Llama4LayerWeightNames {
                input_norm: format!("model.layers.{}.input_layernorm.weight", layer_idx),
                q_proj: format!("model.layers.{}.self_attn.q_proj.weight", layer_idx),
                k_proj: format!("model.layers.{}.self_attn.k_proj.weight", layer_idx),
                v_proj: format!("model.layers.{}.self_attn.v_proj.weight", layer_idx),
                o_proj: format!("model.layers.{}.self_attn.o_proj.weight", layer_idx),
                post_attn_norm: format!(
                    "model.layers.{}.post_attention_layernorm.weight",
                    layer_idx
                ),
                router: format!("model.layers.{}.feed_forward.router.weight", layer_idx),
                shared_experts,
                experts,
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
            names.push(layer.input_norm.as_str());
            names.push(layer.q_proj.as_str());
            names.push(layer.k_proj.as_str());
            names.push(layer.v_proj.as_str());
            names.push(layer.o_proj.as_str());
            names.push(layer.post_attn_norm.as_str());
            names.push(layer.router.as_str());
            if let Some(ref shared) = layer.shared_experts {
                names.push(shared.gate_proj.as_str());
                names.push(shared.up_proj.as_str());
                names.push(shared.down_proj.as_str());
            }
            for expert in &layer.experts {
                names.push(expert.gate_proj.as_str());
                names.push(expert.up_proj.as_str());
                names.push(expert.down_proj.as_str());
            }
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
        let names = Llama4WeightNames::new(2, 128, 1);

        assert_eq!(names.token_embeddings, "model.embed_tokens.weight");
        assert_eq!(names.layers.len(), 2);
        assert_eq!(
            names.layers[0].q_proj,
            "model.layers.0.self_attn.q_proj.weight"
        );
        assert_eq!(
            names.layers[0].router,
            "model.layers.0.feed_forward.router.weight"
        );
        assert!(names.layers[0].shared_experts.is_some());
        assert_eq!(names.layers[0].experts.len(), 128);
        assert_eq!(
            names.layers[0].experts[0].gate_proj,
            "model.layers.0.feed_forward.experts.0.gate_proj.weight"
        );
        assert_eq!(names.final_norm, "model.norm.weight");
        assert_eq!(names.lm_head, "lm_head.weight");
    }

    #[test]
    fn test_weight_names_no_shared() {
        let names = Llama4WeightNames::new(2, 16, 0);
        assert!(names.layers[0].shared_experts.is_none());
    }

    #[test]
    fn test_all_names_count() {
        // 48 layers, 128 experts, 1 shared expert
        let names = Llama4WeightNames::new(48, 128, 1);
        let all = names.all_names();

        // Per layer: input_norm + q + k + v + o + post_attn_norm + router + 3 shared + 128*3 expert
        //          = 6 + 1 + 1 + 3 + 384 = 395
        // Total: token_emb + 395*48 + final_norm + lm_head = 1 + 18960 + 1 + 1 = 18963
        assert_eq!(all.len(), 18963);
    }
}
