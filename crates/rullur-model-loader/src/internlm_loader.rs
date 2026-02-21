//! InternLM weight loading utilities
//!
//! InternLM is a high-quality Chinese-English LLM series featuring:
//! - Dynamic NTK-aware RoPE scaling for extended context
//! - LLaMA-like architecture
//! - Strong multilingual capabilities
//!
//! Models: InternLM-7B, InternLM-20B, InternLM2-7B, InternLM2-20B

use crate::ModelWeights;

/// Weight names for the full InternLM model
pub struct InternLMWeightNames {
    /// Token embedding weight name
    pub token_embeddings: String,

    /// Weight names for each layer
    pub layers: Vec<InternLMLayerWeightNames>,

    /// Final norm weight name
    pub final_norm: String,

    /// LM head weight name
    pub lm_head: String,
}

/// Weight names for a single InternLM layer
#[derive(Clone)]
pub struct InternLMLayerWeightNames {
    pub attn_norm: String,
    /// Fused QKV for InternLM2, separate for InternLM1
    pub wqkv: Option<String>,
    pub q_proj: Option<String>,
    pub k_proj: Option<String>,
    pub v_proj: Option<String>,
    pub o_proj: String,
    pub mlp_norm: String,
    pub gate_proj: String,
    pub up_proj: String,
    pub down_proj: String,
}

impl InternLMWeightNames {
    /// Create weight names for InternLM-1 model (separate Q/K/V)
    ///
    /// Uses LLaMA-style naming:
    /// - model.embed_tokens.weight
    /// - model.layers.{i}.attention_norm.weight
    /// - model.layers.{i}.attention.{wq,wk,wv,wo}.weight
    /// - model.layers.{i}.ffn_norm.weight
    /// - model.layers.{i}.feed_forward.{w1,w2,w3}.weight
    /// - model.norm.weight
    /// - output.weight
    pub fn internlm_1(num_layers: usize) -> Self {
        let mut layers = Vec::with_capacity(num_layers);
        for layer_idx in 0..num_layers {
            layers.push(InternLMLayerWeightNames {
                attn_norm: format!("model.layers.{}.attention_norm.weight", layer_idx),
                wqkv: None,
                q_proj: Some(format!("model.layers.{}.attention.wq.weight", layer_idx)),
                k_proj: Some(format!("model.layers.{}.attention.wk.weight", layer_idx)),
                v_proj: Some(format!("model.layers.{}.attention.wv.weight", layer_idx)),
                o_proj: format!("model.layers.{}.attention.wo.weight", layer_idx),
                mlp_norm: format!("model.layers.{}.ffn_norm.weight", layer_idx),
                gate_proj: format!("model.layers.{}.feed_forward.w1.weight", layer_idx),
                down_proj: format!("model.layers.{}.feed_forward.w2.weight", layer_idx),
                up_proj: format!("model.layers.{}.feed_forward.w3.weight", layer_idx),
            });
        }

        Self {
            token_embeddings: "model.tok_embeddings.weight".to_string(),
            layers,
            final_norm: "model.norm.weight".to_string(),
            lm_head: "output.weight".to_string(),
        }
    }

    /// Create weight names for InternLM-2 model (HuggingFace-style)
    ///
    /// Uses HuggingFace naming with fused QKV:
    /// - model.embed_tokens.weight
    /// - model.layers.{i}.attention_norm.weight
    /// - model.layers.{i}.attention.wqkv.weight (fused)
    /// - model.layers.{i}.attention.wo.weight
    /// - model.layers.{i}.feed_forward_norm.weight
    /// - model.layers.{i}.feed_forward.{w1,w2,w3}.weight
    /// - model.norm.weight
    /// - output.weight
    pub fn internlm_2(num_layers: usize) -> Self {
        let mut layers = Vec::with_capacity(num_layers);
        for layer_idx in 0..num_layers {
            layers.push(InternLMLayerWeightNames {
                attn_norm: format!("model.layers.{}.attention_norm.weight", layer_idx),
                wqkv: Some(format!("model.layers.{}.attention.wqkv.weight", layer_idx)),
                q_proj: None,
                k_proj: None,
                v_proj: None,
                o_proj: format!("model.layers.{}.attention.wo.weight", layer_idx),
                mlp_norm: format!("model.layers.{}.ffn_norm.weight", layer_idx),
                gate_proj: format!("model.layers.{}.feed_forward.w1.weight", layer_idx),
                down_proj: format!("model.layers.{}.feed_forward.w2.weight", layer_idx),
                up_proj: format!("model.layers.{}.feed_forward.w3.weight", layer_idx),
            });
        }

        Self {
            token_embeddings: "model.tok_embeddings.weight".to_string(),
            layers,
            final_norm: "model.norm.weight".to_string(),
            lm_head: "output.weight".to_string(),
        }
    }

    /// InternLM-7B (32 layers)
    pub fn internlm_7b() -> Self {
        Self::internlm_1(32)
    }

    /// InternLM-20B (60 layers)
    pub fn internlm_20b() -> Self {
        Self::internlm_1(60)
    }

    /// InternLM2-7B (32 layers, fused QKV)
    pub fn internlm2_7b() -> Self {
        Self::internlm_2(32)
    }

    /// InternLM2-20B (60 layers, fused QKV)
    pub fn internlm2_20b() -> Self {
        Self::internlm_2(60)
    }

    /// Check if this model uses fused wqkv
    pub fn uses_fused_qkv(&self) -> bool {
        self.layers.first().map_or(false, |l| l.wqkv.is_some())
    }

    /// Get all weight names in order
    pub fn all_names(&self) -> Vec<&str> {
        let mut names = Vec::new();

        names.push(self.token_embeddings.as_str());

        for layer in &self.layers {
            names.push(layer.attn_norm.as_str());

            if let Some(ref wqkv) = layer.wqkv {
                names.push(wqkv.as_str());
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
    fn test_internlm_1_weight_names() {
        let names = InternLMWeightNames::internlm_7b();

        assert_eq!(names.token_embeddings, "model.tok_embeddings.weight");
        assert!(!names.uses_fused_qkv());
        assert!(names.layers[0].q_proj.is_some());
        assert_eq!(
            names.layers[0].q_proj.as_ref().unwrap(),
            "model.layers.0.attention.wq.weight"
        );
    }

    #[test]
    fn test_internlm_2_weight_names() {
        let names = InternLMWeightNames::internlm2_7b();

        assert!(names.uses_fused_qkv());
        assert!(names.layers[0].wqkv.is_some());
        assert_eq!(
            names.layers[0].wqkv.as_ref().unwrap(),
            "model.layers.0.attention.wqkv.weight"
        );
    }

    #[test]
    fn test_internlm_20b_layer_count() {
        let names = InternLMWeightNames::internlm_20b();
        assert_eq!(names.layers.len(), 60);
    }

    #[test]
    fn test_all_names_count_internlm1() {
        let names = InternLMWeightNames::internlm_7b();
        let all = names.all_names();

        // token_emb + (9 per layer * 32) + final_norm + lm_head = 291
        assert_eq!(all.len(), 291);
    }

    #[test]
    fn test_all_names_count_internlm2() {
        let names = InternLMWeightNames::internlm2_7b();
        let all = names.all_names();

        // token_emb + (7 per layer * 32) + final_norm + lm_head = 227
        assert_eq!(all.len(), 227);
    }
}
