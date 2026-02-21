//! Qwen2-VL weight loading utilities
//!
//! Qwen2-VL features:
//! - NaViT-style dynamic resolution (variable image sizes up to 4K)
//! - 2D Rotary Position Embedding (M-RoPE) for spatial awareness
//! - Video support with temporal patches
//! - Qwen2 language model backbone
//!
//! Weight naming follows HuggingFace conventions.

use crate::ModelWeights;

/// Weight names for the full Qwen2-VL model
pub struct Qwen2VLWeightNames {
    /// Vision encoder weights
    pub vision: Qwen2VLVisionWeightNames,

    /// LLM backbone weights (Qwen2-style)
    pub llm: Qwen2VLLLMWeightNames,
}

/// Weight names for Qwen2-VL vision encoder
pub struct Qwen2VLVisionWeightNames {
    /// Patch embedding weight
    pub patch_embed: String,

    /// Transformer layer weights
    pub layers: Vec<Qwen2VLVisionLayerWeightNames>,

    /// Merger (spatial pooling) weights
    pub merger_ln_weight: String,
    pub merger_ln_bias: String,
    pub merger_mlp_fc1_weight: String,
    pub merger_mlp_fc1_bias: String,
    pub merger_mlp_fc2_weight: String,
    pub merger_mlp_fc2_bias: String,
}

/// Weight names for a single Qwen2-VL vision layer
#[derive(Clone)]
pub struct Qwen2VLVisionLayerWeightNames {
    // LayerNorm before attention
    pub ln1_weight: String,
    pub ln1_bias: String,

    // QKV projection (fused)
    pub qkv_weight: String,
    pub qkv_bias: String,

    // Output projection
    pub proj_weight: String,
    pub proj_bias: String,

    // LayerNorm before MLP
    pub ln2_weight: String,
    pub ln2_bias: String,

    // MLP
    pub fc1_weight: String,
    pub fc1_bias: String,
    pub fc2_weight: String,
    pub fc2_bias: String,
}

/// Weight names for Qwen2 LLM backbone
pub struct Qwen2VLLLMWeightNames {
    /// Token embeddings
    pub token_embeddings: String,

    /// Layer weights
    pub layers: Vec<Qwen2VLLLMLayerWeightNames>,

    /// Final norm
    pub final_norm: String,

    /// LM head
    pub lm_head: String,
}

/// Weight names for a single Qwen2 LLM layer
#[derive(Clone)]
pub struct Qwen2VLLLMLayerWeightNames {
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

impl Qwen2VLWeightNames {
    /// Create weight names for Qwen2-VL model
    ///
    /// Weight naming follows HuggingFace Qwen2-VL convention:
    /// - Vision: visual.patch_embed.*, visual.blocks.{i}.*, visual.merger.*
    /// - LLM: model.embed_tokens.*, model.layers.{i}.*, model.norm.*, lm_head.*
    pub fn new(num_vision_layers: usize, num_llm_layers: usize) -> Self {
        Self {
            vision: Qwen2VLVisionWeightNames::new(num_vision_layers),
            llm: Qwen2VLLLMWeightNames::new(num_llm_layers),
        }
    }

    /// Qwen2-VL 2B (32 vision layers, 28 LLM layers)
    pub fn qwen2_vl_2b() -> Self {
        Self::new(32, 28)
    }

    /// Qwen2-VL 7B (32 vision layers, 28 LLM layers)
    pub fn qwen2_vl_7b() -> Self {
        Self::new(32, 28)
    }

    /// Qwen2-VL 72B (32 vision layers, 80 LLM layers)
    pub fn qwen2_vl_72b() -> Self {
        Self::new(32, 80)
    }

    /// Get all weight names for vision encoder
    pub fn vision_names(&self) -> Vec<&str> {
        self.vision.all_names()
    }

    /// Get all weight names for LLM
    pub fn llm_names(&self) -> Vec<&str> {
        self.llm.all_names()
    }

    /// Get all weight names
    pub fn all_names(&self) -> Vec<&str> {
        let mut names = Vec::new();
        names.extend(self.vision_names());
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

impl Qwen2VLVisionWeightNames {
    /// Create vision encoder weight names
    fn new(num_layers: usize) -> Self {
        let prefix = "visual";

        let mut layers = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            layers.push(Qwen2VLVisionLayerWeightNames {
                ln1_weight: format!("{}.blocks.{}.norm1.weight", prefix, i),
                ln1_bias: format!("{}.blocks.{}.norm1.bias", prefix, i),
                qkv_weight: format!("{}.blocks.{}.attn.qkv.weight", prefix, i),
                qkv_bias: format!("{}.blocks.{}.attn.qkv.bias", prefix, i),
                proj_weight: format!("{}.blocks.{}.attn.proj.weight", prefix, i),
                proj_bias: format!("{}.blocks.{}.attn.proj.bias", prefix, i),
                ln2_weight: format!("{}.blocks.{}.norm2.weight", prefix, i),
                ln2_bias: format!("{}.blocks.{}.norm2.bias", prefix, i),
                fc1_weight: format!("{}.blocks.{}.mlp.fc1.weight", prefix, i),
                fc1_bias: format!("{}.blocks.{}.mlp.fc1.bias", prefix, i),
                fc2_weight: format!("{}.blocks.{}.mlp.fc2.weight", prefix, i),
                fc2_bias: format!("{}.blocks.{}.mlp.fc2.bias", prefix, i),
            });
        }

        Self {
            patch_embed: format!("{}.patch_embed.proj.weight", prefix),
            layers,
            merger_ln_weight: format!("{}.merger.ln_q.weight", prefix),
            merger_ln_bias: format!("{}.merger.ln_q.bias", prefix),
            merger_mlp_fc1_weight: format!("{}.merger.mlp.0.weight", prefix),
            merger_mlp_fc1_bias: format!("{}.merger.mlp.0.bias", prefix),
            merger_mlp_fc2_weight: format!("{}.merger.mlp.2.weight", prefix),
            merger_mlp_fc2_bias: format!("{}.merger.mlp.2.bias", prefix),
        }
    }

    /// Get all weight names
    fn all_names(&self) -> Vec<&str> {
        let mut names = Vec::new();

        names.push(self.patch_embed.as_str());

        for layer in &self.layers {
            names.push(layer.ln1_weight.as_str());
            names.push(layer.ln1_bias.as_str());
            names.push(layer.qkv_weight.as_str());
            names.push(layer.qkv_bias.as_str());
            names.push(layer.proj_weight.as_str());
            names.push(layer.proj_bias.as_str());
            names.push(layer.ln2_weight.as_str());
            names.push(layer.ln2_bias.as_str());
            names.push(layer.fc1_weight.as_str());
            names.push(layer.fc1_bias.as_str());
            names.push(layer.fc2_weight.as_str());
            names.push(layer.fc2_bias.as_str());
        }

        names.push(self.merger_ln_weight.as_str());
        names.push(self.merger_ln_bias.as_str());
        names.push(self.merger_mlp_fc1_weight.as_str());
        names.push(self.merger_mlp_fc1_bias.as_str());
        names.push(self.merger_mlp_fc2_weight.as_str());
        names.push(self.merger_mlp_fc2_bias.as_str());

        names
    }
}

impl Qwen2VLLLMWeightNames {
    /// Create Qwen2 LLM weight names
    fn new(num_layers: usize) -> Self {
        let mut layers = Vec::with_capacity(num_layers);
        for i in 0..num_layers {
            layers.push(Qwen2VLLLMLayerWeightNames {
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
    fn test_qwen2_vl_7b_weight_names() {
        let names = Qwen2VLWeightNames::qwen2_vl_7b();

        // Vision encoder
        assert_eq!(names.vision.layers.len(), 32);
        assert_eq!(names.vision.patch_embed, "visual.patch_embed.proj.weight");
        assert_eq!(
            names.vision.layers[0].qkv_weight,
            "visual.blocks.0.attn.qkv.weight"
        );

        // LLM
        assert_eq!(names.llm.layers.len(), 28);
        assert_eq!(names.llm.token_embeddings, "model.embed_tokens.weight");
    }

    #[test]
    fn test_qwen2_vl_72b_weight_names() {
        let names = Qwen2VLWeightNames::qwen2_vl_72b();

        // Same vision encoder
        assert_eq!(names.vision.layers.len(), 32);

        // Larger LLM
        assert_eq!(names.llm.layers.len(), 80);
    }

    #[test]
    fn test_vision_layer_names() {
        let names = Qwen2VLWeightNames::qwen2_vl_7b();
        let layer5 = &names.vision.layers[5];

        assert_eq!(layer5.ln1_weight, "visual.blocks.5.norm1.weight");
        assert_eq!(layer5.fc1_weight, "visual.blocks.5.mlp.fc1.weight");
        assert_eq!(layer5.proj_bias, "visual.blocks.5.attn.proj.bias");
    }

    #[test]
    fn test_merger_weight_names() {
        let names = Qwen2VLWeightNames::qwen2_vl_7b();

        assert_eq!(names.vision.merger_ln_weight, "visual.merger.ln_q.weight");
        assert_eq!(
            names.vision.merger_mlp_fc1_weight,
            "visual.merger.mlp.0.weight"
        );
    }

    #[test]
    fn test_all_names_count() {
        let names = Qwen2VLWeightNames::qwen2_vl_7b();
        let all = names.all_names();

        // Vision: 1 patch + (12 per layer * 32) + 6 merger = 391
        let vision_count = names.vision_names().len();
        // LLM: 1 + (9 per layer * 28) + 1 + 1 = 255
        let llm_count = names.llm_names().len();

        assert_eq!(all.len(), vision_count + llm_count);
    }
}
