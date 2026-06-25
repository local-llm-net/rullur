//! Architecture-family metadata constructors.
//!
//! Split out of `metadata.rs` for organization. All constructors
//! attach to `ModelMetadata` via additional `impl` blocks; call sites
//! are unchanged.

use super::{ModelArchitecture, ModelMetadata};

impl ModelMetadata {
    /// Create metadata for Mamba 130M
    ///
    /// Mamba features:
    /// - Selective State-Space Model (S6)
    /// - O(L) complexity vs O(L^2) for transformers
    /// - No attention mechanism
    pub fn mamba_130m() -> Self {
        Self {
            architecture: ModelArchitecture::Mamba,
            num_layers: 24,
            hidden_size: 768,
            intermediate_size: 1536, // d_inner = 2 * d_model
            num_heads: 1,            // Not used (no attention)
            num_kv_heads: 1,
            vocab_size: 50280,
            max_seq_len: 2048,
            rope_theta: 0.0, // Not used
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

    /// Create metadata for Mamba 1.4B
    pub fn mamba_1_4b() -> Self {
        Self {
            architecture: ModelArchitecture::Mamba,
            num_layers: 48,
            hidden_size: 2048,
            intermediate_size: 4096, // d_inner = 2 * d_model
            num_heads: 1,
            num_kv_heads: 1,
            vocab_size: 50280,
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

    /// Create metadata for Mamba 2.8B
    pub fn mamba_2_8b() -> Self {
        Self {
            architecture: ModelArchitecture::Mamba,
            num_layers: 64,
            hidden_size: 2560,
            intermediate_size: 5120,
            num_heads: 1,
            num_kv_heads: 1,
            vocab_size: 50280,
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

    /// Create metadata for Mamba-2 2.7B
    ///
    /// Mamba-2 features:
    /// - Structured State-Space Duality (SSD)
    /// - Head structure for GPU parallelism
    /// - Chunked scan algorithm
    pub fn mamba2_2_7b() -> Self {
        Self {
            architecture: ModelArchitecture::Mamba2,
            num_layers: 64,
            hidden_size: 2560,
            intermediate_size: 5120,
            num_heads: 64, // Used for SSD head structure
            num_kv_heads: 64,
            vocab_size: 50280,
            max_seq_len: 4096,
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
