//! Architecture-family metadata constructors.
//!
//! Split out of `metadata.rs` for organization. All constructors
//! attach to `ModelMetadata` via additional `impl` blocks; call sites
//! are unchanged.

use super::{ModelArchitecture, ModelMetadata};

impl ModelMetadata {
    /// Create metadata for Qwen2.5 0.5B (smallest)
    ///
    /// Qwen uses:
    /// - SwiGLU activation
    /// - GQA (7:1 ratio)
    /// - Extended RoPE theta (1M)
    /// - Optional attention biases
    pub fn qwen2_5_0_5b() -> Self {
        Self {
            architecture: ModelArchitecture::Qwen,
            num_layers: 24,
            hidden_size: 896,
            intermediate_size: 4864,
            num_heads: 14,
            num_kv_heads: 2, // GQA 7:1
            vocab_size: 151936,
            max_seq_len: 32768,
            rope_theta: 1000000.0, // 1M base (extended)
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
            // Qwen2.5-0.5B ships tied embeddings (no on-disk lm_head.weight)
            // AND q/k/v attention bias (72 bias tensors) — verified from the
            // local checkpoint. See docs/findings/QWEN_SERVING_BLOCKERS.md.
            tie_word_embeddings: true,
            has_attention_bias: true,
            eos_token_id: None,
        }
    }

    /// Create metadata for Qwen2.5 1.5B
    pub fn qwen2_5_1_5b() -> Self {
        Self {
            architecture: ModelArchitecture::Qwen,
            num_layers: 28,
            hidden_size: 1536,
            intermediate_size: 8960,
            num_heads: 12,
            num_kv_heads: 2, // GQA 6:1
            vocab_size: 151936,
            max_seq_len: 32768,
            rope_theta: 1000000.0,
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
            // Qwen2.5-1.5B also ships q/k/v attention bias (Qwen2 arch).
            has_attention_bias: true,
            eos_token_id: None,
        }
    }

    /// Create metadata for Qwen-2.5 7B
    pub fn qwen25_7b() -> Self {
        Self {
            architecture: ModelArchitecture::Qwen25,
            num_layers: 28,
            hidden_size: 3584,
            intermediate_size: 18944,
            num_heads: 28,
            num_kv_heads: 4,
            vocab_size: 152064,
            max_seq_len: 131072,
            rope_theta: 1000000.0,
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

    /// Create metadata for Qwen-2.5 72B
    pub fn qwen25_72b() -> Self {
        Self {
            architecture: ModelArchitecture::Qwen25,
            num_layers: 80,
            hidden_size: 8192,
            intermediate_size: 29568,
            num_heads: 64,
            num_kv_heads: 8,
            vocab_size: 152064,
            max_seq_len: 131072,
            rope_theta: 1000000.0,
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

    /// Create metadata for Qwen-2.5-MoE 57B (A14B)
    ///
    /// Qwen-2.5 MoE: 57B total, ~14B active per token
    pub fn qwen25_moe_57b_a14b() -> Self {
        Self {
            architecture: ModelArchitecture::Qwen25,
            num_layers: 28,
            hidden_size: 3584,
            intermediate_size: 2560,
            num_heads: 28,
            num_kv_heads: 4,
            vocab_size: 151936,
            max_seq_len: 131072,
            rope_theta: 1000000.0,
            rms_norm_eps: 1e-6,
            sliding_window: None,
            num_experts: Some(64),
            num_experts_per_token: Some(8),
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
