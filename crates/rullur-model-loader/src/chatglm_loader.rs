//! ChatGLM weight loading utilities
//!
//! ChatGLM is Zhipu AI's bilingual (Chinese-English) model featuring:
//! - Multi-query attention (MQA) for efficiency
//! - RoPE with rotation interleaving
//! - Custom tokenizer with special tokens
//!
//! Models: ChatGLM-6B, ChatGLM2-6B, ChatGLM3-6B

use crate::ModelWeights;

/// Weight names for the full ChatGLM model
pub struct ChatGLMWeightNames {
    /// Token embedding weight name
    pub token_embeddings: String,

    /// Position embedding weight name (v1 only)
    pub position_embeddings: Option<String>,

    /// Weight names for each layer
    pub layers: Vec<ChatGLMLayerWeightNames>,

    /// Final layer norm weight name
    pub final_norm: String,

    /// LM head weight name
    pub lm_head: String,
}

/// Weight names for a single ChatGLM layer
#[derive(Clone)]
pub struct ChatGLMLayerWeightNames {
    pub input_layernorm: String,
    pub qkv_proj: String, // Fused QKV
    pub o_proj: String,
    pub post_attn_layernorm: String,
    pub mlp_gate_proj: String,  // For GLU variants
    pub mlp_up_proj: String,
    pub mlp_down_proj: String,
}

impl ChatGLMWeightNames {
    /// Create weight names for ChatGLM2/3 model (HuggingFace-style)
    ///
    /// Uses naming pattern:
    /// - transformer.embedding.word_embeddings.weight
    /// - transformer.encoder.layers.{i}.input_layernorm.weight
    /// - transformer.encoder.layers.{i}.self_attention.query_key_value.weight
    /// - transformer.encoder.layers.{i}.self_attention.dense.weight
    /// - transformer.encoder.layers.{i}.post_attention_layernorm.weight
    /// - transformer.encoder.layers.{i}.mlp.dense_h_to_4h.weight
    /// - transformer.encoder.layers.{i}.mlp.dense_4h_to_h.weight
    /// - transformer.encoder.final_layernorm.weight
    /// - transformer.output_layer.weight
    pub fn new(num_layers: usize) -> Self {
        let mut layers = Vec::with_capacity(num_layers);
        for layer_idx in 0..num_layers {
            layers.push(ChatGLMLayerWeightNames {
                input_layernorm: format!(
                    "transformer.encoder.layers.{}.input_layernorm.weight",
                    layer_idx
                ),
                qkv_proj: format!(
                    "transformer.encoder.layers.{}.self_attention.query_key_value.weight",
                    layer_idx
                ),
                o_proj: format!(
                    "transformer.encoder.layers.{}.self_attention.dense.weight",
                    layer_idx
                ),
                post_attn_layernorm: format!(
                    "transformer.encoder.layers.{}.post_attention_layernorm.weight",
                    layer_idx
                ),
                mlp_gate_proj: format!(
                    "transformer.encoder.layers.{}.mlp.dense_h_to_4h.weight",
                    layer_idx
                ),
                mlp_up_proj: format!(
                    "transformer.encoder.layers.{}.mlp.dense_h_to_4h_2.weight",
                    layer_idx
                ),
                mlp_down_proj: format!(
                    "transformer.encoder.layers.{}.mlp.dense_4h_to_h.weight",
                    layer_idx
                ),
            });
        }

        Self {
            token_embeddings: "transformer.embedding.word_embeddings.weight".to_string(),
            position_embeddings: None, // ChatGLM2/3 uses RoPE
            layers,
            final_norm: "transformer.encoder.final_layernorm.weight".to_string(),
            lm_head: "transformer.output_layer.weight".to_string(),
        }
    }

    /// ChatGLM2-6B (28 layers)
    pub fn chatglm2_6b() -> Self {
        Self::new(28)
    }

    /// ChatGLM3-6B (28 layers)
    pub fn chatglm3_6b() -> Self {
        Self::new(28)
    }

    /// Get all weight names in order
    pub fn all_names(&self) -> Vec<&str> {
        let mut names = Vec::new();

        names.push(self.token_embeddings.as_str());
        if let Some(ref pos_emb) = self.position_embeddings {
            names.push(pos_emb.as_str());
        }

        for layer in &self.layers {
            names.push(layer.input_layernorm.as_str());
            names.push(layer.qkv_proj.as_str());
            names.push(layer.o_proj.as_str());
            names.push(layer.post_attn_layernorm.as_str());
            names.push(layer.mlp_gate_proj.as_str());
            names.push(layer.mlp_up_proj.as_str());
            names.push(layer.mlp_down_proj.as_str());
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
        let names = ChatGLMWeightNames::new(2);

        assert_eq!(
            names.token_embeddings,
            "transformer.embedding.word_embeddings.weight"
        );
        assert_eq!(names.layers.len(), 2);
        assert_eq!(
            names.layers[0].qkv_proj,
            "transformer.encoder.layers.0.self_attention.query_key_value.weight"
        );
        assert_eq!(
            names.layers[1].mlp_down_proj,
            "transformer.encoder.layers.1.mlp.dense_4h_to_h.weight"
        );
        assert_eq!(
            names.final_norm,
            "transformer.encoder.final_layernorm.weight"
        );
        assert_eq!(names.lm_head, "transformer.output_layer.weight");
    }

    #[test]
    fn test_chatglm2_6b_layer_count() {
        let names = ChatGLMWeightNames::chatglm2_6b();
        assert_eq!(names.layers.len(), 28);
    }

    #[test]
    fn test_all_names_count() {
        let names = ChatGLMWeightNames::chatglm2_6b();
        let all = names.all_names();

        // token_emb + (7 per layer * 28) + final_norm + lm_head = 199
        assert_eq!(all.len(), 199);
    }
}
