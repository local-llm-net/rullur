//! Architecture-family metadata constructors.
//!
//! Split out of `metadata.rs` for organization. All constructors
//! attach to `ModelMetadata` via additional `impl` blocks; call sites
//! are unchanged.

use super::{ModelArchitecture, ModelMetadata};

impl ModelMetadata {
    /// Create metadata for Phi-3 Mini (3.8B)
    ///
    /// Phi-3 uses:
    /// - SiLU activation (same as LLaMA)
    /// - Fused QKV and gate_up projections
    /// - Standard RoPE (theta=10K)
    /// - Sliding window attention (2047)
    pub fn phi3_mini() -> Self {
        Self {
            architecture: ModelArchitecture::Phi,
            num_layers: 32,
            hidden_size: 3072,
            intermediate_size: 8192,
            num_heads: 32,
            num_kv_heads: 32, // MHA (not GQA)
            vocab_size: 32064,
            max_seq_len: 4096,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
            sliding_window: Some(2047),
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

    /// Create metadata for Phi-4 (14B)
    pub fn phi4_14b() -> Self {
        Self {
            architecture: ModelArchitecture::Phi4,
            num_layers: 40,
            hidden_size: 5120,
            intermediate_size: 17920,
            num_heads: 40,
            num_kv_heads: 10,
            vocab_size: 100352,
            max_seq_len: 16384,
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
