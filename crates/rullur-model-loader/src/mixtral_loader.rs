//! Mixtral weight loading utilities
//!
//! Mixtral uses HuggingFace weight naming with MoE expert structure:
//! - model.layers.{i}.block_sparse_moe.gate.weight (router)
//! - model.layers.{i}.block_sparse_moe.experts.{j}.w1.weight (gate_proj)
//! - model.layers.{i}.block_sparse_moe.experts.{j}.w2.weight (down_proj)
//! - model.layers.{i}.block_sparse_moe.experts.{j}.w3.weight (up_proj)

use crate::ModelWeights;

/// Get weight names for the full Mixtral model
pub struct MixtralWeightNames {
    /// Token embedding weight name
    pub token_embeddings: String,

    /// Weight names for each layer
    pub layers: Vec<MixtralLayerWeightNames>,

    /// Final norm weight name
    pub final_norm: String,

    /// LM head weight name
    pub lm_head: String,
}

/// Weight names for a single Mixtral layer
#[derive(Clone)]
pub struct MixtralLayerWeightNames {
    // Attention weights (same as LLaMA/Mistral)
    pub attn_norm: String,
    pub q_proj: String,
    pub k_proj: String,
    pub v_proj: String,
    pub o_proj: String,
    pub mlp_norm: String,

    // MoE router
    pub router: String,

    // Expert weights
    pub experts: Vec<MixtralExpertWeightNames>,
}

/// Weight names for a single expert
#[derive(Clone)]
pub struct MixtralExpertWeightNames {
    /// Gate projection (w1 in HF naming)
    pub gate_proj: String,
    /// Down projection (w2 in HF naming)
    pub down_proj: String,
    /// Up projection (w3 in HF naming)
    pub up_proj: String,
}

impl MixtralWeightNames {
    /// Create weight names for Mixtral model
    ///
    /// HuggingFace naming convention:
    /// - model.embed_tokens.weight
    /// - model.layers.{i}.input_layernorm.weight
    /// - model.layers.{i}.self_attn.{q,k,v,o}_proj.weight
    /// - model.layers.{i}.post_attention_layernorm.weight
    /// - model.layers.{i}.block_sparse_moe.gate.weight (router)
    /// - model.layers.{i}.block_sparse_moe.experts.{j}.w1.weight (gate)
    /// - model.layers.{i}.block_sparse_moe.experts.{j}.w2.weight (down)
    /// - model.layers.{i}.block_sparse_moe.experts.{j}.w3.weight (up)
    /// - model.norm.weight
    /// - lm_head.weight
    pub fn new(num_layers: usize, num_experts: usize) -> Self {
        let mut layers = Vec::with_capacity(num_layers);
        for layer_idx in 0..num_layers {
            let mut experts = Vec::with_capacity(num_experts);
            for expert_idx in 0..num_experts {
                experts.push(MixtralExpertWeightNames {
                    gate_proj: format!(
                        "model.layers.{}.block_sparse_moe.experts.{}.w1.weight",
                        layer_idx, expert_idx
                    ),
                    down_proj: format!(
                        "model.layers.{}.block_sparse_moe.experts.{}.w2.weight",
                        layer_idx, expert_idx
                    ),
                    up_proj: format!(
                        "model.layers.{}.block_sparse_moe.experts.{}.w3.weight",
                        layer_idx, expert_idx
                    ),
                });
            }

            layers.push(MixtralLayerWeightNames {
                attn_norm: format!("model.layers.{}.input_layernorm.weight", layer_idx),
                q_proj: format!("model.layers.{}.self_attn.q_proj.weight", layer_idx),
                k_proj: format!("model.layers.{}.self_attn.k_proj.weight", layer_idx),
                v_proj: format!("model.layers.{}.self_attn.v_proj.weight", layer_idx),
                o_proj: format!("model.layers.{}.self_attn.o_proj.weight", layer_idx),
                mlp_norm: format!(
                    "model.layers.{}.post_attention_layernorm.weight",
                    layer_idx
                ),
                router: format!("model.layers.{}.block_sparse_moe.gate.weight", layer_idx),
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

    /// Create weight names for Mixtral 8x7B (32 layers, 8 experts)
    pub fn mixtral_8x7b() -> Self {
        Self::new(32, 8)
    }

    /// Create weight names for Mixtral 8x22B (56 layers, 8 experts)
    pub fn mixtral_8x22b() -> Self {
        Self::new(56, 8)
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
            names.push(layer.router.as_str());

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
        let names = MixtralWeightNames::new(2, 8);

        assert_eq!(names.token_embeddings, "model.embed_tokens.weight");
        assert_eq!(names.layers.len(), 2);
        assert_eq!(names.layers[0].experts.len(), 8);
        assert_eq!(
            names.layers[0].q_proj,
            "model.layers.0.self_attn.q_proj.weight"
        );
        assert_eq!(
            names.layers[0].router,
            "model.layers.0.block_sparse_moe.gate.weight"
        );
        assert_eq!(
            names.layers[0].experts[0].gate_proj,
            "model.layers.0.block_sparse_moe.experts.0.w1.weight"
        );
        assert_eq!(
            names.layers[0].experts[7].down_proj,
            "model.layers.0.block_sparse_moe.experts.7.w2.weight"
        );
        assert_eq!(names.final_norm, "model.norm.weight");
        assert_eq!(names.lm_head, "lm_head.weight");
    }

    #[test]
    fn test_mixtral_8x7b_names_count() {
        let names = MixtralWeightNames::mixtral_8x7b();
        let all = names.all_names();

        // token_emb +
        // (6 attn + 1 router + 3*8 expert) * 32 layers +
        // final_norm + lm_head
        // = 1 + (6 + 1 + 24) * 32 + 1 + 1 = 1 + 31*32 + 2 = 995
        // Wait, let me recalculate:
        // Per layer: attn_norm + q + k + v + o + mlp_norm + router + 8*(gate + up + down)
        //          = 6 + 1 + 24 = 31
        // Total = 1 + 31*32 + 2 = 995
        assert_eq!(all.len(), 995);
    }

    #[test]
    fn test_mixtral_8x22b_names_count() {
        let names = MixtralWeightNames::mixtral_8x22b();
        let all = names.all_names();

        // Same formula: 1 + 31*56 + 2 = 1739
        assert_eq!(all.len(), 1739);
    }

    #[test]
    fn test_expert_weight_order() {
        let names = MixtralWeightNames::new(1, 2);

        // Verify expert weights come in the right order
        let all = names.all_names();

        // After mlp_norm and router, we should have expert weights
        let router_idx = all
            .iter()
            .position(|&n| n == "model.layers.0.block_sparse_moe.gate.weight")
            .unwrap();

        assert_eq!(
            all[router_idx + 1],
            "model.layers.0.block_sparse_moe.experts.0.w1.weight"
        );
        assert_eq!(
            all[router_idx + 2],
            "model.layers.0.block_sparse_moe.experts.0.w3.weight"
        );
        assert_eq!(
            all[router_idx + 3],
            "model.layers.0.block_sparse_moe.experts.0.w2.weight"
        );
        assert_eq!(
            all[router_idx + 4],
            "model.layers.0.block_sparse_moe.experts.1.w1.weight"
        );
    }
}
