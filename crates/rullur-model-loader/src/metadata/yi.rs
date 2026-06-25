//! Architecture-family metadata constructors.
//!
//! Split out of `metadata.rs` for organization. All constructors
//! attach to `ModelMetadata` via additional `impl` blocks; call sites
//! are unchanged.

use super::{ModelArchitecture, ModelMetadata};

impl ModelMetadata {
    /// Create metadata for Yi 6B
    ///
    /// Yi features:
    /// - Very high RoPE theta (5M)
    /// - GQA for efficiency
    /// - Long context (200K possible)
    pub fn yi_6b() -> Self {
        Self {
            architecture: ModelArchitecture::Yi,
            num_layers: 32,
            hidden_size: 4096,
            intermediate_size: 11008,
            num_heads: 32,
            num_kv_heads: 4, // GQA 8:1
            vocab_size: 64000,
            max_seq_len: 4096,
            rope_theta: 5000000.0, // 5M for very long context
            rms_norm_eps: 1e-5,
            sliding_window: None,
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

    /// Create metadata for Yi 34B
    pub fn yi_34b() -> Self {
        Self {
            architecture: ModelArchitecture::Yi,
            num_layers: 60,
            hidden_size: 7168,
            intermediate_size: 20480,
            num_heads: 56,
            num_kv_heads: 8, // GQA 7:1
            vocab_size: 64000,
            max_seq_len: 4096,
            rope_theta: 5000000.0,
            rms_norm_eps: 1e-5,
            sliding_window: None,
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
