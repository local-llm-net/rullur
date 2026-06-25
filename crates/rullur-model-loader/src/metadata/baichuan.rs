//! Architecture-family metadata constructors.
//!
//! Split out of `metadata.rs` for organization. All constructors
//! attach to `ModelMetadata` via additional `impl` blocks; call sites
//! are unchanged.

use super::{ModelArchitecture, ModelMetadata};

impl ModelMetadata {
    /// Create metadata for Baichuan 7B
    ///
    /// Baichuan-1 uses RoPE (like LLaMA)
    pub fn baichuan_7b() -> Self {
        Self {
            architecture: ModelArchitecture::Baichuan,
            num_layers: 32,
            hidden_size: 4096,
            intermediate_size: 11008,
            num_heads: 32,
            num_kv_heads: 32,
            vocab_size: 64000,
            max_seq_len: 4096,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-6,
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

    /// Create metadata for Baichuan2 13B
    ///
    /// Baichuan-2 uses ALiBi (like BLOOM)
    pub fn baichuan2_13b() -> Self {
        Self {
            architecture: ModelArchitecture::Baichuan,
            num_layers: 40,
            hidden_size: 5120,
            intermediate_size: 13696,
            num_heads: 40,
            num_kv_heads: 40,
            vocab_size: 125696,
            max_seq_len: 4096,
            rope_theta: 0.0, // ALiBi
            rms_norm_eps: 1e-6,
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
