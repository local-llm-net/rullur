//! Architecture-family metadata constructors.
//!
//! Split out of `metadata.rs` for organization. All constructors
//! attach to `ModelMetadata` via additional `impl` blocks; call sites
//! are unchanged.

use super::{ModelArchitecture, ModelMetadata};

impl ModelMetadata {
    /// Create metadata for GPT-NeoX 20B
    ///
    /// GPT-NeoX features:
    /// - Partial RoPE (25% of dimensions)
    /// - Parallel attention/MLP computation
    /// - Fused QKV projection
    pub fn gpt_neox_20b() -> Self {
        Self {
            architecture: ModelArchitecture::GptNeoX,
            num_layers: 44,
            hidden_size: 6144,
            intermediate_size: 24576,
            num_heads: 64,
            num_kv_heads: 64, // MHA
            vocab_size: 50432,
            max_seq_len: 2048,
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

    /// Create metadata for GPT-J 6B
    pub fn gpt_j_6b() -> Self {
        Self {
            architecture: ModelArchitecture::GptJ,
            num_layers: 28,
            hidden_size: 4096,
            intermediate_size: 16384,
            num_heads: 16,
            num_kv_heads: 16,
            vocab_size: 50400,
            max_seq_len: 2048,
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
}
