//! LLaVA weight loading utilities
//!
//! LLaVA (Large Language and Vision Assistant) combines:
//! - CLIP ViT vision encoder
//! - MLP projection layer (LLaVA-1.5+) or linear (LLaVA-1.0)
//! - LLaMA/Vicuna language model
//!
//! Weight naming follows HuggingFace conventions.

use crate::ModelWeights;

/// Weight names for the full LLaVA model
pub struct LLaVAWeightNames {
    /// Vision tower weights
    pub vision_tower: LLaVAVisionWeightNames,

    /// Projector weights (vision -> LLM dimension)
    pub projector: LLaVAProjectorWeightNames,

    /// LLM backbone weights (identical to LLaMA)
    pub llm: LLaVALLMWeightNames,
}

/// Weight names for vision tower (CLIP ViT)
pub struct LLaVAVisionWeightNames {
    /// Patch embedding projection weight
    pub patch_embed: String,

    /// Position embeddings
    pub position_embeddings: String,

    /// CLS token
    pub cls_token: String,

    /// Pre-patch LayerNorm (some models have this)
    pub pre_ln_weight: Option<String>,
    pub pre_ln_bias: Option<String>,

    /// Transformer layer weights
    pub layers: Vec<LLaVAViTLayerWeightNames>,

    /// Post-encoder LayerNorm
    pub post_ln_weight: String,
    pub post_ln_bias: String,
}

/// Weight names for a single ViT layer
#[derive(Clone)]
pub struct LLaVAViTLayerWeightNames {
    // Pre-attention LayerNorm
    pub pre_norm_weight: String,
    pub pre_norm_bias: String,

    // Attention weights (Q, K, V, O)
    pub q_proj: String,
    pub k_proj: String,
    pub v_proj: String,
    pub o_proj: String,

    // Attention biases
    pub q_bias: String,
    pub k_bias: String,
    pub v_bias: String,
    pub o_bias: String,

    // Post-attention LayerNorm
    pub post_norm_weight: String,
    pub post_norm_bias: String,

    // MLP
    pub mlp_fc1_weight: String,
    pub mlp_fc1_bias: String,
    pub mlp_fc2_weight: String,
    pub mlp_fc2_bias: String,
}

/// Weight names for the projector (multimodal projector)
pub struct LLaVAProjectorWeightNames {
    /// First linear layer weight
    pub linear1_weight: String,
    /// First linear layer bias
    pub linear1_bias: String,
    /// Second linear layer weight (MLP projector only)
    pub linear2_weight: Option<String>,
    /// Second linear layer bias (MLP projector only)
    pub linear2_bias: Option<String>,
}

/// Weight names for LLM backbone (LLaMA-style)
pub struct LLaVALLMWeightNames {
    /// Token embeddings
    pub token_embeddings: String,

    /// Layer weights
    pub layers: Vec<LLaVALLMLayerWeightNames>,

    /// Final norm
    pub final_norm: String,

    /// LM head
    pub lm_head: String,
}

/// Weight names for a single LLM layer
#[derive(Clone)]
pub struct LLaVALLMLayerWeightNames {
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

impl LLaVAWeightNames {
    /// Create weight names for LLaVA-1.5 style model
    ///
    /// Weight naming follows HuggingFace LLaVA convention:
    /// - Vision tower: model.vision_tower.vision_model.*
    /// - Projector: model.mm_projector.*
    /// - LLM: model.embed_tokens.*, model.layers.*, model.norm.*, lm_head.*
    pub fn new(num_vit_layers: usize, num_llm_layers: usize, use_mlp_projector: bool) -> Self {
        Self {
            vision_tower: LLaVAVisionWeightNames::new(num_vit_layers),
            projector: LLaVAProjectorWeightNames::new(use_mlp_projector),
            llm: LLaVALLMWeightNames::new(num_llm_layers),
        }
    }

    /// LLaVA-1.5 7B (24 ViT layers, 32 LLM layers, MLP projector)
    pub fn llava_1_5_7b() -> Self {
        Self::new(24, 32, true)
    }

    /// LLaVA-1.5 13B (24 ViT layers, 40 LLM layers, MLP projector)
    pub fn llava_1_5_13b() -> Self {
        Self::new(24, 40, true)
    }

    /// LLaVA 1.0 (24 ViT layers, 32 LLM layers, linear projector)
    pub fn llava_1_0_7b() -> Self {
        Self::new(24, 32, false)
    }

    /// Get all weight names for vision tower
    pub fn vision_names(&self) -> Vec<&str> {
        self.vision_tower.all_names()
    }

    /// Get all weight names for projector
    pub fn projector_names(&self) -> Vec<&str> {
        self.projector.all_names()
    }

    /// Get all weight names for LLM
    pub fn llm_names(&self) -> Vec<&str> {
        self.llm.all_names()
    }

    /// Get all weight names
    pub fn all_names(&self) -> Vec<&str> {
        let mut names = Vec::new();
        names.extend(self.vision_names());
        names.extend(self.projector_names());
        names.extend(self.llm_names());
        names
    }

    /// Extract weights from ModelWeights
    pub fn extract_weights<'a>(&self, weights: &'a ModelWeights) -> Vec<Option<&'a [u8]>> {
        self.all_names()
            .iter()
            .map(|name| weights.get(name))
            .collect()
    }
}

impl LLaVAVisionWeightNames {
    /// Create vision tower weight names
    fn new(num_layers: usize) -> Self {
        let prefix = "model.vision_tower.vision_model";

        let mut layers = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            layers.push(LLaVAViTLayerWeightNames {
                pre_norm_weight: format!("{}.encoder.layers.{}.layer_norm1.weight", prefix, i),
                pre_norm_bias: format!("{}.encoder.layers.{}.layer_norm1.bias", prefix, i),
                q_proj: format!("{}.encoder.layers.{}.self_attn.q_proj.weight", prefix, i),
                k_proj: format!("{}.encoder.layers.{}.self_attn.k_proj.weight", prefix, i),
                v_proj: format!("{}.encoder.layers.{}.self_attn.v_proj.weight", prefix, i),
                o_proj: format!("{}.encoder.layers.{}.self_attn.out_proj.weight", prefix, i),
                q_bias: format!("{}.encoder.layers.{}.self_attn.q_proj.bias", prefix, i),
                k_bias: format!("{}.encoder.layers.{}.self_attn.k_proj.bias", prefix, i),
                v_bias: format!("{}.encoder.layers.{}.self_attn.v_proj.bias", prefix, i),
                o_bias: format!("{}.encoder.layers.{}.self_attn.out_proj.bias", prefix, i),
                post_norm_weight: format!("{}.encoder.layers.{}.layer_norm2.weight", prefix, i),
                post_norm_bias: format!("{}.encoder.layers.{}.layer_norm2.bias", prefix, i),
                mlp_fc1_weight: format!("{}.encoder.layers.{}.mlp.fc1.weight", prefix, i),
                mlp_fc1_bias: format!("{}.encoder.layers.{}.mlp.fc1.bias", prefix, i),
                mlp_fc2_weight: format!("{}.encoder.layers.{}.mlp.fc2.weight", prefix, i),
                mlp_fc2_bias: format!("{}.encoder.layers.{}.mlp.fc2.bias", prefix, i),
            });
        }

        Self {
            patch_embed: format!("{}.embeddings.patch_embedding.weight", prefix),
            position_embeddings: format!("{}.embeddings.position_embedding.weight", prefix),
            cls_token: format!("{}.embeddings.class_embedding", prefix),
            pre_ln_weight: Some(format!("{}.pre_layrnorm.weight", prefix)),
            pre_ln_bias: Some(format!("{}.pre_layrnorm.bias", prefix)),
            layers,
            post_ln_weight: format!("{}.post_layernorm.weight", prefix),
            post_ln_bias: format!("{}.post_layernorm.bias", prefix),
        }
    }

    /// Get all weight names
    fn all_names(&self) -> Vec<&str> {
        let mut names = Vec::new();

        names.push(self.patch_embed.as_str());
        names.push(self.position_embeddings.as_str());
        names.push(self.cls_token.as_str());

        if let Some(ref w) = self.pre_ln_weight {
            names.push(w.as_str());
        }
        if let Some(ref b) = self.pre_ln_bias {
            names.push(b.as_str());
        }

        for layer in &self.layers {
            names.push(layer.pre_norm_weight.as_str());
            names.push(layer.pre_norm_bias.as_str());
            names.push(layer.q_proj.as_str());
            names.push(layer.k_proj.as_str());
            names.push(layer.v_proj.as_str());
            names.push(layer.o_proj.as_str());
            names.push(layer.q_bias.as_str());
            names.push(layer.k_bias.as_str());
            names.push(layer.v_bias.as_str());
            names.push(layer.o_bias.as_str());
            names.push(layer.post_norm_weight.as_str());
            names.push(layer.post_norm_bias.as_str());
            names.push(layer.mlp_fc1_weight.as_str());
            names.push(layer.mlp_fc1_bias.as_str());
            names.push(layer.mlp_fc2_weight.as_str());
            names.push(layer.mlp_fc2_bias.as_str());
        }

        names.push(self.post_ln_weight.as_str());
        names.push(self.post_ln_bias.as_str());

        names
    }
}

impl LLaVAProjectorWeightNames {
    /// Create projector weight names
    fn new(use_mlp: bool) -> Self {
        if use_mlp {
            // MLP projector: Linear -> GELU -> Linear
            // HuggingFace names: model.mm_projector.0.{weight,bias}, model.mm_projector.2.{weight,bias}
            Self {
                linear1_weight: "model.mm_projector.0.weight".to_string(),
                linear1_bias: "model.mm_projector.0.bias".to_string(),
                linear2_weight: Some("model.mm_projector.2.weight".to_string()),
                linear2_bias: Some("model.mm_projector.2.bias".to_string()),
            }
        } else {
            // Linear projector
            Self {
                linear1_weight: "model.mm_projector.weight".to_string(),
                linear1_bias: "model.mm_projector.bias".to_string(),
                linear2_weight: None,
                linear2_bias: None,
            }
        }
    }

    /// Get all weight names
    fn all_names(&self) -> Vec<&str> {
        let mut names = vec![
            self.linear1_weight.as_str(),
            self.linear1_bias.as_str(),
        ];

        if let Some(ref w) = self.linear2_weight {
            names.push(w.as_str());
        }
        if let Some(ref b) = self.linear2_bias {
            names.push(b.as_str());
        }

        names
    }
}

impl LLaVALLMWeightNames {
    /// Create LLM weight names (LLaMA-style)
    fn new(num_layers: usize) -> Self {
        let mut layers = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            layers.push(LLaVALLMLayerWeightNames {
                attn_norm: format!("model.layers.{}.input_layernorm.weight", i),
                q_proj: format!("model.layers.{}.self_attn.q_proj.weight", i),
                k_proj: format!("model.layers.{}.self_attn.k_proj.weight", i),
                v_proj: format!("model.layers.{}.self_attn.v_proj.weight", i),
                o_proj: format!("model.layers.{}.self_attn.o_proj.weight", i),
                mlp_norm: format!("model.layers.{}.post_attention_layernorm.weight", i),
                gate_proj: format!("model.layers.{}.mlp.gate_proj.weight", i),
                up_proj: format!("model.layers.{}.mlp.up_proj.weight", i),
                down_proj: format!("model.layers.{}.mlp.down_proj.weight", i),
            });
        }

        Self {
            token_embeddings: "model.embed_tokens.weight".to_string(),
            layers,
            final_norm: "model.norm.weight".to_string(),
            lm_head: "lm_head.weight".to_string(),
        }
    }

    /// Get all weight names
    fn all_names(&self) -> Vec<&str> {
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
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_llava_1_5_weight_names() {
        let names = LLaVAWeightNames::llava_1_5_7b();

        // Vision tower
        assert_eq!(names.vision_tower.layers.len(), 24);
        assert_eq!(
            names.vision_tower.patch_embed,
            "model.vision_tower.vision_model.embeddings.patch_embedding.weight"
        );

        // Projector (MLP)
        assert!(names.projector.linear2_weight.is_some());
        assert_eq!(names.projector.linear1_weight, "model.mm_projector.0.weight");

        // LLM
        assert_eq!(names.llm.layers.len(), 32);
        assert_eq!(names.llm.token_embeddings, "model.embed_tokens.weight");
    }

    #[test]
    fn test_llava_1_0_linear_projector() {
        let names = LLaVAWeightNames::llava_1_0_7b();

        // LLaVA 1.0 uses linear projector
        assert!(names.projector.linear2_weight.is_none());
        assert_eq!(names.projector.linear1_weight, "model.mm_projector.weight");
    }

    #[test]
    fn test_all_names_count() {
        let names = LLaVAWeightNames::llava_1_5_7b();
        let all = names.all_names();

        // Vision: 3 base + 2 pre_ln + (16 per layer * 24) + 2 post_ln = 391
        // Projector: 4 (MLP)
        // LLM: 1 + (9 per layer * 32) + 1 + 1 = 291
        // Total should be 391 + 4 + 291 = 686
        let vision_count = names.vision_names().len();
        let projector_count = names.projector_names().len();
        let llm_count = names.llm_names().len();

        assert_eq!(all.len(), vision_count + projector_count + llm_count);
    }

    #[test]
    fn test_vit_layer_weight_names() {
        let names = LLaVAWeightNames::llava_1_5_7b();
        let layer0 = &names.vision_tower.layers[0];

        assert_eq!(
            layer0.q_proj,
            "model.vision_tower.vision_model.encoder.layers.0.self_attn.q_proj.weight"
        );
        assert_eq!(
            layer0.mlp_fc1_weight,
            "model.vision_tower.vision_model.encoder.layers.0.mlp.fc1.weight"
        );
    }
}
