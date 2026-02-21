//! Phi3Vision weight loading utilities
//!
//! Phi3Vision is a vision-language model with:
//! - CLIP-style vision encoder
//! - Image projection layer
//! - Phi-3 language model

/// Weight names for Phi3Vision model
pub struct Phi3VisionWeightNames {
    /// Vision encoder weights
    pub vision: Phi3VisionEncoderWeightNames,
    /// Image projection weights
    pub projection: Phi3VisionProjectionWeightNames,
    /// Language model weights
    pub language: Phi3VisionLLMWeightNames,
}

/// Weight names for vision encoder
pub struct Phi3VisionEncoderWeightNames {
    /// Patch embedding weight
    pub patch_embed: String,
    /// Position embedding
    pub pos_embed: String,
    /// Vision encoder layers
    pub layers: Vec<Phi3VisionEncoderLayerWeightNames>,
    /// Pre-logits norm
    pub norm: String,
}

/// Weight names for a vision encoder layer
#[derive(Clone)]
pub struct Phi3VisionEncoderLayerWeightNames {
    /// Pre-attention norm
    pub ln_1: String,
    /// QKV projection
    pub qkv: String,
    /// Output projection
    pub out_proj: String,
    /// Pre-MLP norm
    pub ln_2: String,
    /// MLP fc1
    pub fc1: String,
    /// MLP fc2
    pub fc2: String,
}

/// Weight names for image projection
pub struct Phi3VisionProjectionWeightNames {
    /// Projection weight
    pub weight: String,
    /// Global GN
    pub glb_gn: String,
    /// Sub GN
    pub sub_gn: String,
}

/// Weight names for Phi-3 language model
pub struct Phi3VisionLLMWeightNames {
    /// Token embedding
    pub embed_tokens: String,
    /// Transformer layers
    pub layers: Vec<Phi3VisionLLMLayerWeightNames>,
    /// Final norm
    pub norm: String,
    /// LM head
    pub lm_head: String,
}

/// Weight names for a language model layer
#[derive(Clone)]
pub struct Phi3VisionLLMLayerWeightNames {
    /// Pre-attention norm
    pub input_layernorm: String,
    /// Fused QKV projection
    pub qkv_proj: String,
    /// Output projection
    pub o_proj: String,
    /// Post-attention norm
    pub post_attention_layernorm: String,
    /// Gate-up fused projection
    pub gate_up_proj: String,
    /// Down projection
    pub down_proj: String,
}

impl Phi3VisionWeightNames {
    /// Create weight names for Phi3Vision model
    pub fn new(num_vision_layers: usize, num_llm_layers: usize) -> Self {
        Self {
            vision: Phi3VisionEncoderWeightNames::new(num_vision_layers),
            projection: Phi3VisionProjectionWeightNames::new(),
            language: Phi3VisionLLMWeightNames::new(num_llm_layers),
        }
    }

    /// Get all weight names in order
    pub fn all_names(&self) -> Vec<&str> {
        let mut names = Vec::new();
        names.extend(self.vision.all_names());
        names.extend(self.projection.all_names());
        names.extend(self.language.all_names());
        names
    }
}

impl Phi3VisionEncoderWeightNames {
    /// Create weight names for vision encoder
    pub fn new(num_layers: usize) -> Self {
        let layers = (0..num_layers)
            .map(|i| Phi3VisionEncoderLayerWeightNames::new(i))
            .collect();

        Self {
            patch_embed: "model.vision_embed_tokens.img_processor.vision_model.embeddings.patch_embedding.weight".to_string(),
            pos_embed: "model.vision_embed_tokens.img_processor.vision_model.embeddings.position_embedding".to_string(),
            layers,
            norm: "model.vision_embed_tokens.img_processor.vision_model.post_layernorm.weight".to_string(),
        }
    }

    /// Get all weight names
    pub fn all_names(&self) -> Vec<&str> {
        let mut names = vec![
            self.patch_embed.as_str(),
            self.pos_embed.as_str(),
        ];

        for layer in &self.layers {
            names.extend(layer.all_names());
        }

        names.push(self.norm.as_str());
        names
    }
}

impl Phi3VisionEncoderLayerWeightNames {
    /// Create weight names for a vision layer
    pub fn new(layer_idx: usize) -> Self {
        let prefix = format!(
            "model.vision_embed_tokens.img_processor.vision_model.encoder.layers.{}",
            layer_idx
        );

        Self {
            ln_1: format!("{}.layer_norm1.weight", prefix),
            qkv: format!("{}.self_attn.qkv.weight", prefix),
            out_proj: format!("{}.self_attn.out_proj.weight", prefix),
            ln_2: format!("{}.layer_norm2.weight", prefix),
            fc1: format!("{}.mlp.fc1.weight", prefix),
            fc2: format!("{}.mlp.fc2.weight", prefix),
        }
    }

    /// Get all weight names for this layer
    pub fn all_names(&self) -> Vec<&str> {
        vec![
            self.ln_1.as_str(),
            self.qkv.as_str(),
            self.out_proj.as_str(),
            self.ln_2.as_str(),
            self.fc1.as_str(),
            self.fc2.as_str(),
        ]
    }
}

impl Phi3VisionProjectionWeightNames {
    /// Create weight names for projection
    pub fn new() -> Self {
        Self {
            weight: "model.vision_embed_tokens.img_projection.weight".to_string(),
            glb_gn: "model.vision_embed_tokens.glb_GN".to_string(),
            sub_gn: "model.vision_embed_tokens.sub_GN".to_string(),
        }
    }

    /// Get all weight names
    pub fn all_names(&self) -> Vec<&str> {
        vec![
            self.weight.as_str(),
            self.glb_gn.as_str(),
            self.sub_gn.as_str(),
        ]
    }
}

impl Default for Phi3VisionProjectionWeightNames {
    fn default() -> Self {
        Self::new()
    }
}

impl Phi3VisionLLMWeightNames {
    /// Create weight names for language model
    pub fn new(num_layers: usize) -> Self {
        let layers = (0..num_layers)
            .map(|i| Phi3VisionLLMLayerWeightNames::new(i))
            .collect();

        Self {
            embed_tokens: "model.embed_tokens.weight".to_string(),
            layers,
            norm: "model.norm.weight".to_string(),
            lm_head: "lm_head.weight".to_string(),
        }
    }

    /// Get all weight names
    pub fn all_names(&self) -> Vec<&str> {
        let mut names = vec![self.embed_tokens.as_str()];

        for layer in &self.layers {
            names.extend(layer.all_names());
        }

        names.push(self.norm.as_str());
        names.push(self.lm_head.as_str());
        names
    }
}

impl Phi3VisionLLMLayerWeightNames {
    /// Create weight names for a language model layer
    pub fn new(layer_idx: usize) -> Self {
        let prefix = format!("model.layers.{}", layer_idx);

        Self {
            input_layernorm: format!("{}.input_layernorm.weight", prefix),
            qkv_proj: format!("{}.self_attn.qkv_proj.weight", prefix),
            o_proj: format!("{}.self_attn.o_proj.weight", prefix),
            post_attention_layernorm: format!("{}.post_attention_layernorm.weight", prefix),
            gate_up_proj: format!("{}.mlp.gate_up_proj.weight", prefix),
            down_proj: format!("{}.mlp.down_proj.weight", prefix),
        }
    }

    /// Get all weight names for this layer
    pub fn all_names(&self) -> Vec<&str> {
        vec![
            self.input_layernorm.as_str(),
            self.qkv_proj.as_str(),
            self.o_proj.as_str(),
            self.post_attention_layernorm.as_str(),
            self.gate_up_proj.as_str(),
            self.down_proj.as_str(),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_phi3vision_weight_names() {
        let names = Phi3VisionWeightNames::new(24, 32);

        assert!(names.vision.patch_embed.contains("patch_embedding"));
        assert!(names.projection.weight.contains("img_projection"));
        assert_eq!(names.language.embed_tokens, "model.embed_tokens.weight");
    }

    #[test]
    fn test_phi3vision_all_names_count() {
        let names = Phi3VisionWeightNames::new(24, 32);
        let all_names = names.all_names();

        // Vision: 2 + 24*6 + 1 = 147
        // Projection: 3
        // Language: 1 + 32*6 + 2 = 195
        // Total: 345
        assert_eq!(all_names.len(), 345);
    }
}
