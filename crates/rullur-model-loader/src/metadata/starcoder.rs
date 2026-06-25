//! Architecture-family metadata constructors.
//!
//! Split out of `metadata.rs` for organization. All constructors
//! attach to `ModelMetadata` via additional `impl` blocks; call sites
//! are unchanged.

use super::{ModelArchitecture, ModelMetadata};

impl ModelMetadata {
    /// Create metadata for StarCoder 15.5B
    ///
    /// StarCoder features:
    /// - Multi-Query Attention (1 KV head)
    /// - GELU activation
    /// - 8K context length
    pub fn starcoder_15b() -> Self {
        Self {
            architecture: ModelArchitecture::StarCoder,
            num_layers: 40,
            hidden_size: 6144,
            intermediate_size: 24576, // 4x hidden
            num_heads: 48,
            num_kv_heads: 1, // MQA
            vocab_size: 49152,
            max_seq_len: 8192,
            rope_theta: 10000.0,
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

    /// Create metadata for StarCoder2 3B
    pub fn starcoder2_3b() -> Self {
        Self {
            architecture: ModelArchitecture::StarCoder,
            num_layers: 30,
            hidden_size: 2560,
            intermediate_size: 10240,
            num_heads: 32,
            num_kv_heads: 2, // GQA 16:1
            vocab_size: 49152,
            max_seq_len: 16384, // Extended context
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

    /// Create metadata for StarCoder2 7B
    pub fn starcoder2_7b() -> Self {
        Self {
            architecture: ModelArchitecture::StarCoder,
            num_layers: 32,
            hidden_size: 4608,
            intermediate_size: 18432,
            num_heads: 36,
            num_kv_heads: 4, // GQA 9:1
            vocab_size: 49152,
            max_seq_len: 16384,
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
