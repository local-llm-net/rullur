//! Architecture-family metadata constructors.
//!
//! Split out of `metadata.rs` for organization. All constructors
//! attach to `ModelMetadata` via additional `impl` blocks; call sites
//! are unchanged.

use super::{ModelArchitecture, ModelMetadata};

impl ModelMetadata {
    /// Create metadata for Falcon 7B
    ///
    /// Falcon features:
    /// - ALiBi positional encoding (not RoPE)
    /// - Multi-Query Attention (1 KV head)
    /// - Parallel attention/MLP computation
    pub fn falcon_7b() -> Self {
        Self {
            architecture: ModelArchitecture::Falcon,
            num_layers: 32,
            hidden_size: 4544,
            intermediate_size: 18176, // 4x hidden
            num_heads: 71,
            num_kv_heads: 1, // MQA
            vocab_size: 65024,
            max_seq_len: 2048,
            rope_theta: 0.0, // Not used (ALiBi)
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

    /// Create metadata for Falcon 40B
    pub fn falcon_40b() -> Self {
        Self {
            architecture: ModelArchitecture::Falcon,
            num_layers: 60,
            hidden_size: 8192,
            intermediate_size: 32768,
            num_heads: 128,
            num_kv_heads: 8, // GQA (not MQA)
            vocab_size: 65024,
            max_seq_len: 2048,
            rope_theta: 0.0,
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
