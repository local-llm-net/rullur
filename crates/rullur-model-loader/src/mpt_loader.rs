//! MPT (MosaicML Pretrained Transformer) weight loading utilities
//!
//! MPT is MosaicML's transformer model featuring:
//! - ALiBi positional encoding (no learned positional embeddings)
//! - No biases in attention and MLP layers
//! - Multi-head attention with optional flash attention
//!
//! Models: MPT-7B, MPT-30B

use crate::ModelWeights;

/// Weight names for the full MPT model
pub struct MptWeightNames {
    /// Token embedding weight name
    pub token_embeddings: String,

    /// Weight names for each layer
    pub layers: Vec<MptLayerWeightNames>,

    /// Final layer norm weight name
    pub final_norm: String,

    /// LM head weight name (often tied with embeddings)
    pub lm_head: Option<String>,
}

/// Weight names for a single MPT layer
#[derive(Clone)]
pub struct MptLayerWeightNames {
    pub norm_1: String,
    pub attn_wqkv: String, // Fused QKV
    pub attn_out_proj: String,
    pub norm_2: String,
    pub ffn_up_proj: String,
    pub ffn_down_proj: String,
}

impl MptWeightNames {
    /// Create weight names for MPT model (HuggingFace-style)
    ///
    /// Uses naming pattern:
    /// - transformer.wte.weight
    /// - transformer.blocks.{i}.norm_1.weight
    /// - transformer.blocks.{i}.attn.Wqkv.weight
    /// - transformer.blocks.{i}.attn.out_proj.weight
    /// - transformer.blocks.{i}.norm_2.weight
    /// - transformer.blocks.{i}.ffn.up_proj.weight
    /// - transformer.blocks.{i}.ffn.down_proj.weight
    /// - transformer.norm_f.weight
    pub fn new(num_layers: usize, tie_word_embeddings: bool) -> Self {
        let mut layers = Vec::with_capacity(num_layers);
        for layer_idx in 0..num_layers {
            layers.push(MptLayerWeightNames {
                norm_1: format!("transformer.blocks.{}.norm_1.weight", layer_idx),
                attn_wqkv: format!("transformer.blocks.{}.attn.Wqkv.weight", layer_idx),
                attn_out_proj: format!("transformer.blocks.{}.attn.out_proj.weight", layer_idx),
                norm_2: format!("transformer.blocks.{}.norm_2.weight", layer_idx),
                ffn_up_proj: format!("transformer.blocks.{}.ffn.up_proj.weight", layer_idx),
                ffn_down_proj: format!("transformer.blocks.{}.ffn.down_proj.weight", layer_idx),
            });
        }

        Self {
            token_embeddings: "transformer.wte.weight".to_string(),
            layers,
            final_norm: "transformer.norm_f.weight".to_string(),
            // MPT often ties embeddings with LM head
            lm_head: if tie_word_embeddings {
                None
            } else {
                Some("lm_head.weight".to_string())
            },
        }
    }

    /// MPT-7B (32 layers, tied embeddings)
    pub fn mpt_7b() -> Self {
        Self::new(32, true)
    }

    /// MPT-30B (48 layers, tied embeddings)
    pub fn mpt_30b() -> Self {
        Self::new(48, true)
    }

    /// Get all weight names in order
    pub fn all_names(&self) -> Vec<&str> {
        let mut names = Vec::new();

        names.push(self.token_embeddings.as_str());

        for layer in &self.layers {
            names.push(layer.norm_1.as_str());
            names.push(layer.attn_wqkv.as_str());
            names.push(layer.attn_out_proj.as_str());
            names.push(layer.norm_2.as_str());
            names.push(layer.ffn_up_proj.as_str());
            names.push(layer.ffn_down_proj.as_str());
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
    fn test_weight_names() {
        let names = MptWeightNames::new(2, false);

        assert_eq!(names.token_embeddings, "transformer.wte.weight");
        assert_eq!(names.layers.len(), 2);
        assert_eq!(
            names.layers[0].attn_wqkv,
            "transformer.blocks.0.attn.Wqkv.weight"
        );
        assert_eq!(
            names.layers[1].ffn_up_proj,
            "transformer.blocks.1.ffn.up_proj.weight"
        );
        assert_eq!(names.final_norm, "transformer.norm_f.weight");
        assert!(names.lm_head.is_some());
    }

    #[test]
    fn test_mpt_7b_layer_count() {
        let names = MptWeightNames::mpt_7b();
        assert_eq!(names.layers.len(), 32);
        // Tied embeddings
        assert!(names.lm_head.is_none());
    }

    #[test]
    fn test_mpt_30b_layer_count() {
        let names = MptWeightNames::mpt_30b();
        assert_eq!(names.layers.len(), 48);
    }

    #[test]
    fn test_all_names_count() {
        let names = MptWeightNames::mpt_7b();
        let all = names.all_names();

        // token_emb + (6 per layer * 32) + final_norm = 194 (no lm_head since tied)
        assert_eq!(all.len(), 194);
    }
}
