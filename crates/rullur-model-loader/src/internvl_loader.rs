//! InternVL weight loading utilities
//!
//! InternVL is a vision-language model with:
//! - Vision encoder (InternViT)
//! - MLP projection layer
//! - Language model (InternLM/Llama-style)

/// Weight names for InternVL model
pub struct InternVLWeightNames {
    /// Vision encoder weights
    pub vision: InternVLVisionWeightNames,
    /// Projection layer weights
    pub projector: InternVLProjectorWeightNames,
    /// Language model weights
    pub language: InternVLLanguageWeightNames,
}

/// Weight names for InternVL vision encoder
pub struct InternVLVisionWeightNames {
    /// Patch embedding projection weight
    pub patch_embed: String,
    /// Position embedding
    pub pos_embed: String,
    /// CLS token
    pub cls_token: String,
    /// Vision encoder layers
    pub layers: Vec<InternVLVisionLayerWeightNames>,
    /// Final norm weight
    pub norm: String,
}

/// Weight names for a vision encoder layer
#[derive(Clone)]
pub struct InternVLVisionLayerWeightNames {
    /// Pre-attention norm
    pub norm1: String,
    /// QKV projection
    pub qkv: String,
    /// Output projection
    pub proj: String,
    /// Pre-MLP norm
    pub norm2: String,
    /// MLP fc1
    pub fc1: String,
    /// MLP fc2
    pub fc2: String,
}

/// Weight names for InternVL projector
pub struct InternVLProjectorWeightNames {
    /// First linear layer weight
    pub linear1_weight: String,
    /// First linear layer bias
    pub linear1_bias: String,
    /// Second linear layer weight
    pub linear2_weight: String,
    /// Second linear layer bias
    pub linear2_bias: String,
}

/// Weight names for InternVL language model
pub struct InternVLLanguageWeightNames {
    /// Token embedding
    pub embed_tokens: String,
    /// Transformer layers
    pub layers: Vec<InternVLLLMLayerWeightNames>,
    /// Final norm
    pub norm: String,
    /// LM head
    pub lm_head: String,
}

/// Weight names for a language model layer
#[derive(Clone)]
pub struct InternVLLLMLayerWeightNames {
    /// Pre-attention norm
    pub input_layernorm: String,
    /// Q projection
    pub q_proj: String,
    /// K projection
    pub k_proj: String,
    /// V projection
    pub v_proj: String,
    /// Output projection
    pub o_proj: String,
    /// Post-attention norm
    pub post_attention_layernorm: String,
    /// Gate projection (SwiGLU)
    pub gate_proj: String,
    /// Up projection (SwiGLU)
    pub up_proj: String,
    /// Down projection
    pub down_proj: String,
}

impl InternVLWeightNames {
    /// Create weight names for InternVL model
    pub fn new(num_vision_layers: usize, num_llm_layers: usize) -> Self {
        Self {
            vision: InternVLVisionWeightNames::new(num_vision_layers),
            projector: InternVLProjectorWeightNames::new(),
            language: InternVLLanguageWeightNames::new(num_llm_layers),
        }
    }

    /// Get all weight names in order
    pub fn all_names(&self) -> Vec<&str> {
        let mut names = Vec::new();
        names.extend(self.vision.all_names());
        names.extend(self.projector.all_names());
        names.extend(self.language.all_names());
        names
    }
}

impl InternVLVisionWeightNames {
    /// Create weight names for vision encoder
    pub fn new(num_layers: usize) -> Self {
        let layers = (0..num_layers)
            .map(|i| InternVLVisionLayerWeightNames::new(i))
            .collect();

        Self {
            patch_embed: "vision_model.embeddings.patch_embedding.weight".to_string(),
            pos_embed: "vision_model.embeddings.position_embedding".to_string(),
            cls_token: "vision_model.embeddings.cls_token".to_string(),
            layers,
            norm: "vision_model.encoder.norm.weight".to_string(),
        }
    }

    /// Get all weight names
    pub fn all_names(&self) -> Vec<&str> {
        let mut names = vec![
            self.patch_embed.as_str(),
            self.pos_embed.as_str(),
            self.cls_token.as_str(),
        ];

        for layer in &self.layers {
            names.extend(layer.all_names());
        }

        names.push(self.norm.as_str());
        names
    }
}

impl InternVLVisionLayerWeightNames {
    /// Create weight names for a vision layer
    pub fn new(layer_idx: usize) -> Self {
        let prefix = format!("vision_model.encoder.layers.{}", layer_idx);

        Self {
            norm1: format!("{}.norm1.weight", prefix),
            qkv: format!("{}.attn.qkv.weight", prefix),
            proj: format!("{}.attn.proj.weight", prefix),
            norm2: format!("{}.norm2.weight", prefix),
            fc1: format!("{}.mlp.fc1.weight", prefix),
            fc2: format!("{}.mlp.fc2.weight", prefix),
        }
    }

    /// Get all weight names for this layer
    pub fn all_names(&self) -> Vec<&str> {
        vec![
            self.norm1.as_str(),
            self.qkv.as_str(),
            self.proj.as_str(),
            self.norm2.as_str(),
            self.fc1.as_str(),
            self.fc2.as_str(),
        ]
    }
}

impl InternVLProjectorWeightNames {
    /// Create weight names for projector
    pub fn new() -> Self {
        Self {
            linear1_weight: "mlp1.0.weight".to_string(),
            linear1_bias: "mlp1.0.bias".to_string(),
            linear2_weight: "mlp1.2.weight".to_string(),
            linear2_bias: "mlp1.2.bias".to_string(),
        }
    }

    /// Get all weight names
    pub fn all_names(&self) -> Vec<&str> {
        vec![
            self.linear1_weight.as_str(),
            self.linear1_bias.as_str(),
            self.linear2_weight.as_str(),
            self.linear2_bias.as_str(),
        ]
    }
}

impl Default for InternVLProjectorWeightNames {
    fn default() -> Self {
        Self::new()
    }
}

impl InternVLLanguageWeightNames {
    /// Create weight names for language model
    pub fn new(num_layers: usize) -> Self {
        let layers = (0..num_layers)
            .map(|i| InternVLLLMLayerWeightNames::new(i))
            .collect();

        Self {
            embed_tokens: "language_model.model.embed_tokens.weight".to_string(),
            layers,
            norm: "language_model.model.norm.weight".to_string(),
            lm_head: "language_model.lm_head.weight".to_string(),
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

impl InternVLLLMLayerWeightNames {
    /// Create weight names for a language model layer
    pub fn new(layer_idx: usize) -> Self {
        let prefix = format!("language_model.model.layers.{}", layer_idx);

        Self {
            input_layernorm: format!("{}.input_layernorm.weight", prefix),
            q_proj: format!("{}.self_attn.q_proj.weight", prefix),
            k_proj: format!("{}.self_attn.k_proj.weight", prefix),
            v_proj: format!("{}.self_attn.v_proj.weight", prefix),
            o_proj: format!("{}.self_attn.o_proj.weight", prefix),
            post_attention_layernorm: format!("{}.post_attention_layernorm.weight", prefix),
            gate_proj: format!("{}.mlp.gate_proj.weight", prefix),
            up_proj: format!("{}.mlp.up_proj.weight", prefix),
            down_proj: format!("{}.mlp.down_proj.weight", prefix),
        }
    }

    /// Get all weight names for this layer
    pub fn all_names(&self) -> Vec<&str> {
        vec![
            self.input_layernorm.as_str(),
            self.q_proj.as_str(),
            self.k_proj.as_str(),
            self.v_proj.as_str(),
            self.o_proj.as_str(),
            self.post_attention_layernorm.as_str(),
            self.gate_proj.as_str(),
            self.up_proj.as_str(),
            self.down_proj.as_str(),
        ]
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_internvl_weight_names() {
        let names = InternVLWeightNames::new(24, 32);

        assert_eq!(
            names.vision.patch_embed,
            "vision_model.embeddings.patch_embedding.weight"
        );
        assert_eq!(names.projector.linear1_weight, "mlp1.0.weight");
        assert_eq!(
            names.language.embed_tokens,
            "language_model.model.embed_tokens.weight"
        );
    }

    #[test]
    fn test_internvl_vision_layer_names() {
        let layer = InternVLVisionLayerWeightNames::new(0);

        assert_eq!(layer.norm1, "vision_model.encoder.layers.0.norm1.weight");
        assert_eq!(layer.qkv, "vision_model.encoder.layers.0.attn.qkv.weight");
        assert_eq!(layer.proj, "vision_model.encoder.layers.0.attn.proj.weight");
    }

    #[test]
    fn test_internvl_llm_layer_names() {
        let layer = InternVLLLMLayerWeightNames::new(0);

        assert_eq!(
            layer.input_layernorm,
            "language_model.model.layers.0.input_layernorm.weight"
        );
        assert_eq!(
            layer.q_proj,
            "language_model.model.layers.0.self_attn.q_proj.weight"
        );
    }

    #[test]
    fn test_internvl_all_names_count() {
        let names = InternVLWeightNames::new(24, 32);
        let all_names = names.all_names();

        // Vision: 3 + (6 * 24) + 1 = 148
        // Projector: 4
        // Language: 1 + (9 * 32) + 2 = 291
        // Total: 148 + 4 + 291 = 443
        assert_eq!(all_names.len(), 443);
    }
}
