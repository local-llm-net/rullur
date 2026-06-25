//! Architecture-family metadata constructors.
//!
//! Split out of `metadata.rs` for organization. All constructors
//! attach to `ModelMetadata` via additional `impl` blocks; call sites
//! are unchanged.

use super::{ModelArchitecture, ModelMetadata};

impl ModelMetadata {
    /// Create metadata for Command-R (35B)
    ///
    /// Command-R features:
    /// - Sliding window attention interleaved with global attention
    /// - Global attention every 4th layer
    /// - 128K context length
    /// - 256K vocabulary
    pub fn command_r() -> Self {
        Self {
            architecture: ModelArchitecture::CommandR,
            num_layers: 40,
            hidden_size: 8192,
            intermediate_size: 22528,
            num_heads: 64,
            num_kv_heads: 8, // GQA
            vocab_size: 256000,
            max_seq_len: 131072, // 128K context
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
            sliding_window: Some(4096), // Sliding window for non-global layers
            num_experts: None,
            num_experts_per_token: None,
            kv_lora_rank: None,
            q_lora_rank: None,
            num_shared_experts: None,
            first_moe_layer: None,
            routed_scaling_factor: None,
            rope_head_dim: None,
            tie_word_embeddings: false,
            has_attention_bias: false,
            eos_token_id: None,
        }
    }

    /// Create metadata for Command-R+ (104B)
    pub fn command_r_plus() -> Self {
        Self {
            architecture: ModelArchitecture::CommandR,
            num_layers: 64,
            hidden_size: 12288,
            intermediate_size: 33792,
            num_heads: 96,
            num_kv_heads: 8, // GQA
            vocab_size: 256000,
            max_seq_len: 131072, // 128K context
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
            sliding_window: Some(4096),
            num_experts: None,
            num_experts_per_token: None,
            kv_lora_rank: None,
            q_lora_rank: None,
            num_shared_experts: None,
            first_moe_layer: None,
            routed_scaling_factor: None,
            rope_head_dim: None,
            tie_word_embeddings: false,
            has_attention_bias: false,
            eos_token_id: None,
        }
    }
}
