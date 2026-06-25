//! Architecture-family metadata constructors.
//!
//! Split out of `metadata.rs` for organization. All constructors
//! attach to `ModelMetadata` via additional `impl` blocks; call sites
//! are unchanged.

use super::{ModelArchitecture, ModelMetadata};

impl ModelMetadata {
    /// Create metadata for Gemma 2B
    ///
    /// Gemma uses:
    /// - GELU activation (not SwiGLU)
    /// - Multi-Query Attention (1 KV head)
    /// - Large vocabulary (256K)
    pub fn gemma_2b() -> Self {
        Self {
            architecture: ModelArchitecture::Gemma,
            num_layers: 18,
            hidden_size: 2048,
            intermediate_size: 16384, // 8x hidden (larger FFN)
            num_heads: 8,
            num_kv_heads: 1,    // Multi-Query Attention (MQA)
            vocab_size: 256000, // Large vocab
            max_seq_len: 8192,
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

    /// Create metadata for Gemma-2 9B
    ///
    /// Gemma-2 alternates sliding window and global attention per layer
    /// Uses GeGLU and knowledge distillation
    pub fn gemma2_9b() -> Self {
        Self {
            architecture: ModelArchitecture::Gemma2,
            num_layers: 42,
            hidden_size: 3584,
            intermediate_size: 14336,
            num_heads: 16,
            num_kv_heads: 2,
            vocab_size: 256000,
            max_seq_len: 8192,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-6,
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

    /// Create metadata for Gemma-2 27B
    pub fn gemma2_27b() -> Self {
        Self {
            architecture: ModelArchitecture::Gemma2,
            num_layers: 46,
            hidden_size: 4608,
            intermediate_size: 36864,
            num_heads: 32,
            num_kv_heads: 4,
            vocab_size: 256000,
            max_seq_len: 8192,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-6,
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
