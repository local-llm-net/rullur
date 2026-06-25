//! Architecture-family metadata constructors.
//!
//! Split out of `metadata.rs` for organization. All constructors
//! attach to `ModelMetadata` via additional `impl` blocks; call sites
//! are unchanged.

use super::{ModelArchitecture, ModelMetadata};

impl ModelMetadata {
    /// Create metadata for Mistral 7B v0.1
    pub fn mistral_7b() -> Self {
        Self {
            architecture: ModelArchitecture::Mistral,
            num_layers: 32,
            hidden_size: 4096,
            intermediate_size: 14336,
            num_heads: 32,
            num_kv_heads: 8, // GQA
            vocab_size: 32000,
            max_seq_len: 32768, // Extended context
            rope_theta: 10000.0,
            rms_norm_eps: 1e-5,
            sliding_window: Some(4096), // 4k sliding window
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

    /// Create metadata for Mistral 7B v0.3 (updated version)
    pub fn mistral_7b_v0_3() -> Self {
        Self {
            architecture: ModelArchitecture::Mistral,
            num_layers: 32,
            hidden_size: 4096,
            intermediate_size: 14336,
            num_heads: 32,
            num_kv_heads: 8,   // GQA
            vocab_size: 32768, // Extended vocab
            max_seq_len: 32768,
            rope_theta: 1000000.0, // Extended RoPE theta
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

    /// Create metadata for Mixtral 8x7B
    ///
    /// Mixtral is a Sparse Mixture of Experts (SMoE) model with:
    /// - 8 experts per layer (each expert is ~7B parameters)
    /// - Top-2 routing (2 experts active per token)
    /// - Total ~47B parameters, but only ~13B active per token
    pub fn mixtral_8x7b() -> Self {
        Self {
            architecture: ModelArchitecture::Mixtral,
            num_layers: 32,
            hidden_size: 4096,
            intermediate_size: 14336, // Per expert
            num_heads: 32,
            num_kv_heads: 8, // GQA
            vocab_size: 32000,
            max_seq_len: 32768,
            rope_theta: 1000000.0,
            rms_norm_eps: 1e-5,
            sliding_window: Some(4096),
            num_experts: Some(8),
            num_experts_per_token: Some(2),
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

    /// Create metadata for Mixtral 8x22B
    ///
    /// Larger MoE model with:
    /// - 8 experts per layer (each expert is ~22B parameters)
    /// - Top-2 routing
    /// - Total ~176B parameters, but only ~44B active per token
    pub fn mixtral_8x22b() -> Self {
        Self {
            architecture: ModelArchitecture::Mixtral,
            num_layers: 56,
            hidden_size: 6144,
            intermediate_size: 16384, // Per expert
            num_heads: 48,
            num_kv_heads: 8, // GQA
            vocab_size: 32768,
            max_seq_len: 65536,
            rope_theta: 1000000.0,
            rms_norm_eps: 1e-5,
            sliding_window: None, // No sliding window in 8x22B
            num_experts: Some(8),
            num_experts_per_token: Some(2),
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

    /// Create metadata for Mistral Small v0.3 (24B)
    pub fn mistral_small_v03_24b() -> Self {
        Self {
            architecture: ModelArchitecture::MistralV03,
            num_layers: 40,
            hidden_size: 5120,
            intermediate_size: 32768,
            num_heads: 32,
            num_kv_heads: 8,
            vocab_size: 32768,
            max_seq_len: 131072,
            rope_theta: 100000000.0,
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

    /// Create metadata for Pixtral 12B (multimodal)
    pub fn pixtral_12b() -> Self {
        Self {
            architecture: ModelArchitecture::Pixtral,
            num_layers: 40,
            hidden_size: 5120,
            intermediate_size: 14336,
            num_heads: 32,
            num_kv_heads: 8,
            vocab_size: 32000,
            max_seq_len: 131072,
            rope_theta: 100000000.0,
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
