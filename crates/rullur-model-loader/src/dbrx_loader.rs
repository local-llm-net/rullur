//! DBRX weight loading utilities
//!
//! DBRX is a Mixture of Experts model from Databricks with:
//! - 16 experts, top-4 routing
//! - 40 layers, 6144 hidden, 10752 intermediate
//! - GQA with 48 heads, 8 KV heads
//! - RoPE positional embeddings
//! - SwiGLU activation

/// Weight names for DBRX model
pub struct DbrxWeightNames {
    /// Token embedding weights
    pub token_embeddings: String,
    /// Per-layer weights
    pub layers: Vec<DbrxLayerWeightNames>,
    /// Final norm weight
    pub final_norm: String,
    /// LM head weights
    pub lm_head: String,
}

/// Weight names for a single DBRX transformer layer
#[derive(Clone)]
pub struct DbrxLayerWeightNames {
    /// Pre-attention normalization weight
    pub attn_norm: String,
    /// Fused QKV projection weight
    pub wqkv: String,
    /// Output projection weight
    pub out_proj: String,
    /// Pre-MLP normalization weight
    pub mlp_norm: String,
    /// Router weight
    pub router: String,
    /// Expert weights (16 experts)
    pub experts: Vec<DbrxExpertWeightNames>,
}

/// Weight names for a single DBRX expert
#[derive(Clone)]
pub struct DbrxExpertWeightNames {
    /// Gate projection weight (w1)
    pub w1: String,
    /// Up projection weight (v1)
    pub v1: String,
    /// Down projection weight (w2)
    pub w2: String,
}

impl DbrxWeightNames {
    /// Create weight names for DBRX model
    pub fn new(num_layers: usize, num_experts: usize) -> Self {
        let layers = (0..num_layers)
            .map(|i| DbrxLayerWeightNames::new(i, num_experts))
            .collect();

        Self {
            token_embeddings: "transformer.wte.weight".to_string(),
            layers,
            final_norm: "transformer.norm_f.weight".to_string(),
            lm_head: "lm_head.weight".to_string(),
        }
    }

    /// Get all weight names in order
    pub fn all_names(&self) -> Vec<&str> {
        let mut names = Vec::new();
        names.push(self.token_embeddings.as_str());

        for layer in &self.layers {
            names.extend(layer.all_names());
        }

        names.push(self.final_norm.as_str());
        names.push(self.lm_head.as_str());
        names
    }
}

impl DbrxLayerWeightNames {
    /// Create weight names for a DBRX layer
    pub fn new(layer_idx: usize, num_experts: usize) -> Self {
        let prefix = format!("transformer.blocks.{}", layer_idx);

        let experts = (0..num_experts)
            .map(|e| DbrxExpertWeightNames {
                w1: format!("{}.ffn.experts.mlp.{}.w1.weight", prefix, e),
                v1: format!("{}.ffn.experts.mlp.{}.v1.weight", prefix, e),
                w2: format!("{}.ffn.experts.mlp.{}.w2.weight", prefix, e),
            })
            .collect();

        Self {
            attn_norm: format!("{}.norm_attn_norm.weight", prefix),
            wqkv: format!("{}.attn.Wqkv.weight", prefix),
            out_proj: format!("{}.attn.out_proj.weight", prefix),
            mlp_norm: format!("{}.norm_mlp_norm.weight", prefix),
            router: format!("{}.ffn.router.weight", prefix),
            experts,
        }
    }

    /// Get all weight names for this layer
    pub fn all_names(&self) -> Vec<&str> {
        let mut names = vec![
            self.attn_norm.as_str(),
            self.wqkv.as_str(),
            self.out_proj.as_str(),
            self.mlp_norm.as_str(),
            self.router.as_str(),
        ];

        for expert in &self.experts {
            names.push(expert.w1.as_str());
            names.push(expert.v1.as_str());
            names.push(expert.w2.as_str());
        }

        names
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_dbrx_weight_names() {
        let names = DbrxWeightNames::new(40, 16);

        assert_eq!(names.token_embeddings, "transformer.wte.weight");
        assert_eq!(names.final_norm, "transformer.norm_f.weight");
        assert_eq!(names.lm_head, "lm_head.weight");
        assert_eq!(names.layers.len(), 40);
    }

    #[test]
    fn test_dbrx_layer_weight_names() {
        let layer = DbrxLayerWeightNames::new(0, 16);

        assert_eq!(
            layer.attn_norm,
            "transformer.blocks.0.norm_attn_norm.weight"
        );
        assert_eq!(layer.wqkv, "transformer.blocks.0.attn.Wqkv.weight");
        assert_eq!(layer.out_proj, "transformer.blocks.0.attn.out_proj.weight");
        assert_eq!(layer.mlp_norm, "transformer.blocks.0.norm_mlp_norm.weight");
        assert_eq!(layer.router, "transformer.blocks.0.ffn.router.weight");
        assert_eq!(layer.experts.len(), 16);
        assert_eq!(
            layer.experts[0].w1,
            "transformer.blocks.0.ffn.experts.mlp.0.w1.weight"
        );
        assert_eq!(
            layer.experts[0].v1,
            "transformer.blocks.0.ffn.experts.mlp.0.v1.weight"
        );
        assert_eq!(
            layer.experts[0].w2,
            "transformer.blocks.0.ffn.experts.mlp.0.w2.weight"
        );
    }

    #[test]
    fn test_dbrx_all_names_count() {
        let names = DbrxWeightNames::new(40, 16);
        let all_names = names.all_names();

        // token_emb + (5 base + 48 expert weights per layer * 40) + final_norm + lm_head
        // = 1 + (5 + 48) * 40 + 1 + 1 = 1 + 2120 + 2 = 2123
        assert_eq!(all_names.len(), 2123);
    }

    #[test]
    fn test_dbrx_expert_weight_names() {
        let layer = DbrxLayerWeightNames::new(5, 16);
        let expert = &layer.experts[7];

        assert_eq!(
            expert.w1,
            "transformer.blocks.5.ffn.experts.mlp.7.w1.weight"
        );
        assert_eq!(
            expert.v1,
            "transformer.blocks.5.ffn.experts.mlp.7.v1.weight"
        );
        assert_eq!(
            expert.w2,
            "transformer.blocks.5.ffn.experts.mlp.7.w2.weight"
        );
    }
}
