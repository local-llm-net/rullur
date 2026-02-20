//! Command-R weight loading utilities
//!
//! Command-R/Command-R+ uses a LLaMA-like architecture with:
//! - Sliding window attention interleaved with global attention
//! - Standard RoPE positional encoding
//! - GQA (Grouped Query Attention)
//! - SwiGLU activation
//! - 256K vocabulary
//!
//! HuggingFace weight naming convention (Cohere style):
//! - model.embed_tokens.weight
//! - model.layers.{i}.input_layernorm.weight
//! - model.layers.{i}.self_attn.q_proj.weight
//! - model.layers.{i}.self_attn.k_proj.weight
//! - model.layers.{i}.self_attn.v_proj.weight
//! - model.layers.{i}.self_attn.o_proj.weight
//! - model.layers.{i}.post_attention_layernorm.weight
//! - model.layers.{i}.mlp.gate_proj.weight
//! - model.layers.{i}.mlp.up_proj.weight
//! - model.layers.{i}.mlp.down_proj.weight
//! - model.norm.weight
//! - lm_head.weight

use crate::ModelWeights;

/// Weight names for the full Command-R model
pub struct CommandRWeightNames {
    /// Token embedding weight name
    pub token_embeddings: String,

    /// Weight names for each layer
    pub layers: Vec<CommandRLayerWeightNames>,

    /// Final norm weight name
    pub final_norm: String,

    /// LM head weight name
    pub lm_head: String,
}

/// Weight names for a single Command-R layer
#[derive(Clone)]
pub struct CommandRLayerWeightNames {
    // Pre-attention normalization
    pub attn_norm: String,

    // Attention weights
    pub q_proj: String,
    pub k_proj: String,
    pub v_proj: String,
    pub o_proj: String,

    // Post-attention normalization
    pub mlp_norm: String,

    // MLP weights
    pub gate_proj: String,
    pub up_proj: String,
    pub down_proj: String,

    // Whether this layer uses global attention (vs sliding window)
    pub is_global_attention: bool,
}

impl CommandRWeightNames {
    /// Create weight names for Command-R model
    ///
    /// # Arguments
    /// * `num_layers` - Total number of transformer layers
    /// * `sliding_window_pattern` - Pattern for sliding window attention
    ///   e.g., [4] means every 4th layer uses global attention
    pub fn new(num_layers: usize, sliding_window_pattern: usize) -> Self {
        let mut layers = Vec::with_capacity(num_layers);

        for layer_idx in 0..num_layers {
            // Global attention on every Nth layer (pattern)
            let is_global = (layer_idx + 1) % sliding_window_pattern == 0;

            layers.push(CommandRLayerWeightNames {
                attn_norm: format!("model.layers.{}.input_layernorm.weight", layer_idx),
                q_proj: format!("model.layers.{}.self_attn.q_proj.weight", layer_idx),
                k_proj: format!("model.layers.{}.self_attn.k_proj.weight", layer_idx),
                v_proj: format!("model.layers.{}.self_attn.v_proj.weight", layer_idx),
                o_proj: format!("model.layers.{}.self_attn.o_proj.weight", layer_idx),
                mlp_norm: format!("model.layers.{}.post_attention_layernorm.weight", layer_idx),
                gate_proj: format!("model.layers.{}.mlp.gate_proj.weight", layer_idx),
                up_proj: format!("model.layers.{}.mlp.up_proj.weight", layer_idx),
                down_proj: format!("model.layers.{}.mlp.down_proj.weight", layer_idx),
                is_global_attention: is_global,
            });
        }

        Self {
            token_embeddings: "model.embed_tokens.weight".to_string(),
            layers,
            final_norm: "model.norm.weight".to_string(),
            lm_head: "lm_head.weight".to_string(),
        }
    }

    /// Create weight names for Command-R (35B)
    ///
    /// - 40 layers
    /// - Global attention every 4th layer
    /// - 8192 hidden size
    /// - 64 heads, 8 KV heads
    pub fn command_r() -> Self {
        Self::new(40, 4)
    }

    /// Create weight names for Command-R+ (104B)
    ///
    /// - 64 layers
    /// - Global attention every 4th layer
    /// - 12288 hidden size
    /// - 96 heads, 8 KV heads
    pub fn command_r_plus() -> Self {
        Self::new(64, 4)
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

    /// Get indices of layers that use global attention
    pub fn global_attention_layers(&self) -> Vec<usize> {
        self.layers
            .iter()
            .enumerate()
            .filter(|(_, layer)| layer.is_global_attention)
            .map(|(idx, _)| idx)
            .collect()
    }

    /// Check if a layer uses global attention
    pub fn is_global_attention(&self, layer_idx: usize) -> bool {
        if layer_idx < self.layers.len() {
            self.layers[layer_idx].is_global_attention
        } else {
            false
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_command_r_weight_names() {
        let names = CommandRWeightNames::command_r();

        assert_eq!(names.token_embeddings, "model.embed_tokens.weight");
        assert_eq!(names.layers.len(), 40);
        assert_eq!(names.final_norm, "model.norm.weight");
        assert_eq!(names.lm_head, "lm_head.weight");

        // Check layer 0 weight names
        assert_eq!(
            names.layers[0].q_proj,
            "model.layers.0.self_attn.q_proj.weight"
        );
        assert_eq!(
            names.layers[0].gate_proj,
            "model.layers.0.mlp.gate_proj.weight"
        );
    }

    #[test]
    fn test_global_attention_pattern() {
        let names = CommandRWeightNames::new(16, 4);

        // Layers 3, 7, 11, 15 should use global attention (every 4th, 0-indexed)
        assert!(!names.layers[0].is_global_attention);
        assert!(!names.layers[1].is_global_attention);
        assert!(!names.layers[2].is_global_attention);
        assert!(names.layers[3].is_global_attention);  // 4th layer (index 3)
        assert!(!names.layers[4].is_global_attention);
        assert!(names.layers[7].is_global_attention);  // 8th layer (index 7)
        assert!(names.layers[11].is_global_attention); // 12th layer (index 11)
        assert!(names.layers[15].is_global_attention); // 16th layer (index 15)
    }

    #[test]
    fn test_global_attention_layers() {
        let names = CommandRWeightNames::new(16, 4);

        let global_layers = names.global_attention_layers();
        assert_eq!(global_layers, vec![3, 7, 11, 15]);
    }

    #[test]
    fn test_command_r_plus() {
        let names = CommandRWeightNames::command_r_plus();

        assert_eq!(names.layers.len(), 64);

        // Count global attention layers
        let global_count = names.global_attention_layers().len();
        assert_eq!(global_count, 16); // 64 / 4 = 16
    }

    #[test]
    fn test_all_names_count() {
        let names = CommandRWeightNames::new(4, 2);
        let all = names.all_names();

        // Per layer: 9 weights (attn_norm, q, k, v, o, mlp_norm, gate, up, down)
        // Global: 3 (embed, final_norm, lm_head)
        // Total: 4 * 9 + 3 = 39
        assert_eq!(all.len(), 39);
    }
}
