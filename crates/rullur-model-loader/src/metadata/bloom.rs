//! Architecture-family metadata constructors.
//!
//! Split out of `metadata.rs` for organization. All constructors
//! attach to `ModelMetadata` via additional `impl` blocks; call sites
//! are unchanged.

use super::{ModelArchitecture, ModelMetadata};

impl ModelMetadata {
    /// Create metadata for BLOOM 7B
    ///
    /// BLOOM features:
    /// - ALiBi positional encoding
    /// - LayerNorm (not RMSNorm)
    /// - Large vocabulary (250K)
    pub fn bloom_7b() -> Self {
        Self {
            architecture: ModelArchitecture::Bloom,
            num_layers: 30,
            hidden_size: 4096,
            intermediate_size: 16384,
            num_heads: 32,
            num_kv_heads: 32, // MHA
            vocab_size: 250880,
            max_seq_len: 2048,
            rope_theta: 0.0,    // Not used (ALiBi)
            rms_norm_eps: 1e-5, // LayerNorm eps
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

    /// Create metadata for BLOOM 176B
    ///
    /// The largest BLOOM model with 176 billion parameters
    pub fn bloom_176b() -> Self {
        Self {
            architecture: ModelArchitecture::Bloom,
            num_layers: 70,
            hidden_size: 14336,
            intermediate_size: 57344, // 4x hidden
            num_heads: 112,
            num_kv_heads: 112, // MHA
            vocab_size: 250880,
            max_seq_len: 2048,
            rope_theta: 0.0,    // Not used (ALiBi)
            rms_norm_eps: 1e-5, // LayerNorm eps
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
