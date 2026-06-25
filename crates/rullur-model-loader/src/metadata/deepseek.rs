//! Architecture-family metadata constructors.
//!
//! Split out of `metadata.rs` for organization. All constructors
//! attach to `ModelMetadata` via additional `impl` blocks; call sites
//! are unchanged.

use super::{ModelArchitecture, ModelMetadata};

impl ModelMetadata {
    /// Create metadata for DeepSeek-V2-Lite (16B active, 236B total)
    ///
    /// DeepSeek-V2 features:
    /// - Multi-head Latent Attention (MLA) for KV cache compression
    /// - Fine-grained MoE with 64 experts + 2 shared experts
    /// - First layer is dense, rest are MoE
    pub fn deepseek_v2_lite() -> Self {
        Self {
            architecture: ModelArchitecture::DeepSeekV2,
            num_layers: 27,
            hidden_size: 2048,
            intermediate_size: 10944, // Per expert
            num_heads: 16,
            num_kv_heads: 16, // Before MLA compression
            vocab_size: 102400,
            max_seq_len: 163840, // 160K context
            rope_theta: 10000.0,
            rms_norm_eps: 1e-6,
            sliding_window: None,
            num_experts: Some(64),
            num_experts_per_token: Some(6),
            kv_lora_rank: Some(512),
            q_lora_rank: Some(1536),
            num_shared_experts: Some(2),
            first_moe_layer: Some(1),
            routed_scaling_factor: Some(1.0),
            rope_head_dim: Some(64),
            tie_word_embeddings: false,
            has_attention_bias: false,
            eos_token_id: None,
        }
    }

    /// Create metadata for DeepSeek-V2 (21B active, 236B total)
    ///
    /// Note: num_heads is set such that head_dim (hidden/num_heads) = 128,
    /// which must be > rope_head_dim for MLA to work correctly.
    pub fn deepseek_v2() -> Self {
        Self {
            architecture: ModelArchitecture::DeepSeekV2,
            num_layers: 60,
            hidden_size: 5120,
            intermediate_size: 12288, // Per expert
            num_heads: 40,            // 5120/40 = 128 head_dim > 64 rope_head_dim
            num_kv_heads: 40,
            vocab_size: 102400,
            max_seq_len: 163840,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-6,
            sliding_window: None,
            num_experts: Some(160),
            num_experts_per_token: Some(6),
            kv_lora_rank: Some(512),
            q_lora_rank: Some(1536),
            num_shared_experts: Some(2),
            first_moe_layer: Some(1),
            routed_scaling_factor: Some(1.0),
            rope_head_dim: Some(64),
            tie_word_embeddings: false,
            has_attention_bias: false,
            eos_token_id: None,
        }
    }

    /// Create metadata for DeepSeek-V3 (37B active, 671B total)
    ///
    /// DeepSeek-V3 improvements:
    /// - Auxiliary-loss-free load balancing
    /// - Multi-token prediction
    /// - 256 routed experts + 1 shared expert
    ///
    /// Note: num_heads is set such that head_dim (hidden/num_heads) = 128,
    /// which must be > rope_head_dim for MLA to work correctly.
    pub fn deepseek_v3() -> Self {
        Self {
            architecture: ModelArchitecture::DeepSeekV3,
            num_layers: 61,
            hidden_size: 7168,
            intermediate_size: 18432, // Per expert
            num_heads: 56,            // 7168/56 = 128 head_dim > 64 rope_head_dim
            num_kv_heads: 56,
            vocab_size: 129280,
            max_seq_len: 163840,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-6,
            sliding_window: None,
            num_experts: Some(256),
            num_experts_per_token: Some(8),
            kv_lora_rank: Some(512),
            q_lora_rank: Some(1536),
            num_shared_experts: Some(1),
            first_moe_layer: Some(1),
            routed_scaling_factor: Some(2.5), // V3 uses higher scaling
            rope_head_dim: Some(64),
            tie_word_embeddings: false,
            has_attention_bias: false,
            eos_token_id: None,
        }
    }
}
