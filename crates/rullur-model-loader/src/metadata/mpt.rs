//! Architecture-family metadata constructors.
//!
//! Split out of `metadata.rs` for organization. All constructors
//! attach to `ModelMetadata` via additional `impl` blocks; call sites
//! are unchanged.

use super::{ModelArchitecture, ModelMetadata};

impl ModelMetadata {
    /// Create metadata for MPT 7B
    ///
    /// MPT features:
    /// - ALiBi positional encoding
    /// - No attention biases
    /// - Optional prefix LM mode
    pub fn mpt_7b() -> Self {
        Self {
            architecture: ModelArchitecture::Mpt,
            num_layers: 32,
            hidden_size: 4096,
            intermediate_size: 16384, // 4x hidden
            num_heads: 32,
            num_kv_heads: 32, // MHA
            vocab_size: 50432,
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

    /// Create metadata for MPT 30B
    pub fn mpt_30b() -> Self {
        Self {
            architecture: ModelArchitecture::Mpt,
            num_layers: 48,
            hidden_size: 7168,
            intermediate_size: 28672,
            num_heads: 64,
            num_kv_heads: 8, // GQA
            vocab_size: 50432,
            max_seq_len: 8192,
            rope_theta: 0.0, // ALiBi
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
