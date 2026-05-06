//! DeepSeek weight loading utilities
//!
//! DeepSeek-V2/V3 uses a unique architecture with:
//! - Multi-head Latent Attention (MLA): Compresses KV cache into low-dimensional latent space
//! - Fine-grained Mixture of Experts (MoE): 256 experts with shared experts
//!
//! HuggingFace weight naming convention:
//! - model.layers.{i}.self_attn.q_a_proj.weight (query down-projection)
//! - model.layers.{i}.self_attn.q_b_proj.weight (query up-projection)
//! - model.layers.{i}.self_attn.kv_a_proj_with_mqa.weight (KV compression)
//! - model.layers.{i}.self_attn.kv_b_proj.weight (KV decompression)
//! - model.layers.{i}.self_attn.o_proj.weight (output projection)
//! - model.layers.{i}.mlp.gate.weight (MoE router)
//! - model.layers.{i}.mlp.experts.{j}.{gate,up,down}_proj.weight (routed experts)
//! - model.layers.{i}.mlp.shared_experts.{gate,up,down}_proj.weight (shared experts)

use crate::ModelWeights;

/// Weight names for the full DeepSeek model
pub struct DeepSeekWeightNames {
    /// Token embedding weight name
    pub token_embeddings: String,

    /// Weight names for each layer
    pub layers: Vec<DeepSeekLayerWeightNames>,

    /// Final norm weight name
    pub final_norm: String,

    /// LM head weight name
    pub lm_head: String,
}

/// Weight names for a single DeepSeek layer
#[derive(Clone)]
pub struct DeepSeekLayerWeightNames {
    // Pre-attention normalization
    pub attn_norm: String,

    // MLA attention weights
    pub q_a_proj: String,  // Query down-projection [hidden, kv_lora_rank]
    pub q_b_proj: String,  // Query up-projection [num_heads * head_dim, kv_lora_rank]
    pub kv_a_proj: String, // KV compression [kv_lora_rank, hidden]
    pub kv_b_proj: String, // KV decompression [num_kv_heads * head_dim * 2, kv_lora_rank]
    pub o_proj: String,    // Output projection

    // Post-attention normalization
    pub mlp_norm: String,

    // MoE router (for MoE layers)
    pub router: Option<String>,

    // Shared experts (always active)
    pub shared_experts: Option<DeepSeekExpertWeightNames>,

    // Routed experts
    pub experts: Vec<DeepSeekExpertWeightNames>,

    // For dense layers (non-MoE)
    pub dense_gate_proj: Option<String>,
    pub dense_up_proj: Option<String>,
    pub dense_down_proj: Option<String>,
}

/// Weight names for a single expert (or shared expert block)
#[derive(Clone)]
pub struct DeepSeekExpertWeightNames {
    /// Gate projection
    pub gate_proj: String,
    /// Up projection
    pub up_proj: String,
    /// Down projection
    pub down_proj: String,
}

impl DeepSeekWeightNames {
    /// Create weight names for DeepSeek model
    ///
    /// # Arguments
    /// * `num_layers` - Total number of transformer layers
    /// * `num_experts` - Number of routed experts per MoE layer
    /// * `num_shared_experts` - Number of shared experts (typically 1)
    /// * `first_moe_layer` - First layer to use MoE (earlier layers are dense)
    pub fn new(
        num_layers: usize,
        num_experts: usize,
        num_shared_experts: usize,
        first_moe_layer: usize,
    ) -> Self {
        let mut layers = Vec::with_capacity(num_layers);

        for layer_idx in 0..num_layers {
            let is_moe_layer = layer_idx >= first_moe_layer;

            let (router, shared_experts, experts, dense_gate, dense_up, dense_down) =
                if is_moe_layer {
                    // MoE layer
                    let router = Some(format!("model.layers.{}.mlp.gate.weight", layer_idx));

                    let shared = if num_shared_experts > 0 {
                        Some(DeepSeekExpertWeightNames {
                            gate_proj: format!(
                                "model.layers.{}.mlp.shared_experts.gate_proj.weight",
                                layer_idx
                            ),
                            up_proj: format!(
                                "model.layers.{}.mlp.shared_experts.up_proj.weight",
                                layer_idx
                            ),
                            down_proj: format!(
                                "model.layers.{}.mlp.shared_experts.down_proj.weight",
                                layer_idx
                            ),
                        })
                    } else {
                        None
                    };

                    let mut expert_weights = Vec::with_capacity(num_experts);
                    for expert_idx in 0..num_experts {
                        expert_weights.push(DeepSeekExpertWeightNames {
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

                    (router, shared, expert_weights, None, None, None)
                } else {
                    // Dense layer
                    let gate = Some(format!("model.layers.{}.mlp.gate_proj.weight", layer_idx));
                    let up = Some(format!("model.layers.{}.mlp.up_proj.weight", layer_idx));
                    let down = Some(format!("model.layers.{}.mlp.down_proj.weight", layer_idx));

                    (None, None, Vec::new(), gate, up, down)
                };

            layers.push(DeepSeekLayerWeightNames {
                attn_norm: format!("model.layers.{}.input_layernorm.weight", layer_idx),
                q_a_proj: format!("model.layers.{}.self_attn.q_a_proj.weight", layer_idx),
                q_b_proj: format!("model.layers.{}.self_attn.q_b_proj.weight", layer_idx),
                kv_a_proj: format!(
                    "model.layers.{}.self_attn.kv_a_proj_with_mqa.weight",
                    layer_idx
                ),
                kv_b_proj: format!("model.layers.{}.self_attn.kv_b_proj.weight", layer_idx),
                o_proj: format!("model.layers.{}.self_attn.o_proj.weight", layer_idx),
                mlp_norm: format!("model.layers.{}.post_attention_layernorm.weight", layer_idx),
                router,
                shared_experts,
                experts,
                dense_gate_proj: dense_gate,
                dense_up_proj: dense_up,
                dense_down_proj: dense_down,
            });
        }

        Self {
            token_embeddings: "model.embed_tokens.weight".to_string(),
            layers,
            final_norm: "model.norm.weight".to_string(),
            lm_head: "lm_head.weight".to_string(),
        }
    }

    /// Create weight names for DeepSeek-V2-Lite (16B active, 236B total)
    /// Smaller version for testing
    pub fn deepseek_v2_lite() -> Self {
        Self::new(
            27, // num_layers
            64, // num_experts
            2,  // num_shared_experts
            1,  // first_moe_layer (layer 0 is dense)
        )
    }

    /// Create weight names for DeepSeek-V2 (21B active, 236B total)
    pub fn deepseek_v2() -> Self {
        Self::new(
            60,  // num_layers
            160, // num_experts
            2,   // num_shared_experts
            1,   // first_moe_layer
        )
    }

    /// Create weight names for DeepSeek-V3 (37B active, 671B total)
    pub fn deepseek_v3() -> Self {
        Self::new(
            61,  // num_layers
            256, // num_experts
            1,   // num_shared_experts
            1,   // first_moe_layer
        )
    }

    /// Get all weight names in order
    pub fn all_names(&self) -> Vec<&str> {
        let mut names = Vec::new();

        names.push(self.token_embeddings.as_str());

        for layer in &self.layers {
            // Attention weights
            names.push(layer.attn_norm.as_str());
            names.push(layer.q_a_proj.as_str());
            names.push(layer.q_b_proj.as_str());
            names.push(layer.kv_a_proj.as_str());
            names.push(layer.kv_b_proj.as_str());
            names.push(layer.o_proj.as_str());
            names.push(layer.mlp_norm.as_str());

            // MLP weights
            if let Some(ref router) = layer.router {
                // MoE layer
                names.push(router.as_str());

                // Shared experts first
                if let Some(ref shared) = layer.shared_experts {
                    names.push(shared.gate_proj.as_str());
                    names.push(shared.up_proj.as_str());
                    names.push(shared.down_proj.as_str());
                }

                // Routed experts
                for expert in &layer.experts {
                    names.push(expert.gate_proj.as_str());
                    names.push(expert.up_proj.as_str());
                    names.push(expert.down_proj.as_str());
                }
            } else {
                // Dense layer
                if let Some(ref gate) = layer.dense_gate_proj {
                    names.push(gate.as_str());
                }
                if let Some(ref up) = layer.dense_up_proj {
                    names.push(up.as_str());
                }
                if let Some(ref down) = layer.dense_down_proj {
                    names.push(down.as_str());
                }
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

    /// Check if a layer is an MoE layer
    pub fn is_moe_layer(&self, layer_idx: usize) -> bool {
        layer_idx < self.layers.len() && self.layers[layer_idx].router.is_some()
    }

    /// Get the number of experts for an MoE layer
    pub fn num_experts(&self, layer_idx: usize) -> usize {
        if layer_idx < self.layers.len() {
            self.layers[layer_idx].experts.len()
        } else {
            0
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_deepseek_v2_lite_weight_names() {
        let names = DeepSeekWeightNames::deepseek_v2_lite();

        assert_eq!(names.token_embeddings, "model.embed_tokens.weight");
        assert_eq!(names.layers.len(), 27);
        assert_eq!(names.final_norm, "model.norm.weight");
        assert_eq!(names.lm_head, "lm_head.weight");

        // First layer should be dense
        assert!(names.layers[0].router.is_none());
        assert!(names.layers[0].dense_gate_proj.is_some());

        // Second layer should be MoE
        assert!(names.layers[1].router.is_some());
        assert!(names.layers[1].shared_experts.is_some());
        assert_eq!(names.layers[1].experts.len(), 64);
    }

    #[test]
    fn test_mla_weight_names() {
        let names = DeepSeekWeightNames::new(2, 8, 1, 0);

        // Check MLA weight naming
        assert_eq!(
            names.layers[0].q_a_proj,
            "model.layers.0.self_attn.q_a_proj.weight"
        );
        assert_eq!(
            names.layers[0].q_b_proj,
            "model.layers.0.self_attn.q_b_proj.weight"
        );
        assert_eq!(
            names.layers[0].kv_a_proj,
            "model.layers.0.self_attn.kv_a_proj_with_mqa.weight"
        );
        assert_eq!(
            names.layers[0].kv_b_proj,
            "model.layers.0.self_attn.kv_b_proj.weight"
        );
    }

    #[test]
    fn test_moe_layer_detection() {
        let names = DeepSeekWeightNames::new(5, 8, 1, 2);

        assert!(!names.is_moe_layer(0)); // Dense
        assert!(!names.is_moe_layer(1)); // Dense
        assert!(names.is_moe_layer(2)); // MoE
        assert!(names.is_moe_layer(3)); // MoE
        assert!(names.is_moe_layer(4)); // MoE
    }

    #[test]
    fn test_shared_expert_weight_names() {
        let names = DeepSeekWeightNames::new(1, 4, 1, 0);

        let shared = names.layers[0].shared_experts.as_ref().unwrap();
        assert_eq!(
            shared.gate_proj,
            "model.layers.0.mlp.shared_experts.gate_proj.weight"
        );
        assert_eq!(
            shared.up_proj,
            "model.layers.0.mlp.shared_experts.up_proj.weight"
        );
        assert_eq!(
            shared.down_proj,
            "model.layers.0.mlp.shared_experts.down_proj.weight"
        );
    }

    #[test]
    fn test_routed_expert_weight_names() {
        let names = DeepSeekWeightNames::new(1, 4, 0, 0);

        assert_eq!(names.layers[0].experts.len(), 4);
        assert_eq!(
            names.layers[0].experts[0].gate_proj,
            "model.layers.0.mlp.experts.0.gate_proj.weight"
        );
        assert_eq!(
            names.layers[0].experts[3].down_proj,
            "model.layers.0.mlp.experts.3.down_proj.weight"
        );
    }

    #[test]
    fn test_all_names_count() {
        // Small model: 2 layers, all MoE with 4 experts and 1 shared expert
        let names = DeepSeekWeightNames::new(2, 4, 1, 0);
        let all = names.all_names();

        // Per layer:
        // - 7 attention weights (attn_norm, q_a, q_b, kv_a, kv_b, o, mlp_norm)
        // - 1 router
        // - 3 shared expert weights
        // - 4 * 3 = 12 routed expert weights
        // Total per layer: 7 + 1 + 3 + 12 = 23
        // Global: 1 (embed) + 2 * 23 + 2 (norm + lm_head) = 1 + 46 + 2 = 49
        assert_eq!(all.len(), 49);
    }
}
