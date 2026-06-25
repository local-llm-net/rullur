//! Architecture-family metadata constructors.
//!
//! Split out of `metadata.rs` for organization. All constructors
//! attach to `ModelMetadata` via additional `impl` blocks; call sites
//! are unchanged.

use super::{ModelArchitecture, ModelMetadata};

impl ModelMetadata {
    /// Create metadata for StableLM 3B
    ///
    /// StableLM features:
    /// - Partial RoPE (like GPT-NeoX)
    /// - Can use parallel or sequential attention/MLP
    pub fn stablelm_3b() -> Self {
        Self {
            architecture: ModelArchitecture::StableLM,
            num_layers: 32,
            hidden_size: 2560,
            intermediate_size: 6912,
            num_heads: 32,
            num_kv_heads: 32,
            vocab_size: 50304,
            max_seq_len: 4096,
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

    /// Create metadata for Granite-3.0 8B (IBM)
    ///
    /// Dense transformer with GQA, SwiGLU
    pub fn granite_8b() -> Self {
        Self {
            architecture: ModelArchitecture::Granite,
            num_layers: 40,
            hidden_size: 4096,
            intermediate_size: 14336,
            num_heads: 32,
            num_kv_heads: 8,
            vocab_size: 49152,
            max_seq_len: 8192,
            rope_theta: 500000.0,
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

    /// Create metadata for Whisper-base (audio)
    pub fn whisper_base() -> Self {
        Self {
            architecture: ModelArchitecture::Whisper,
            num_layers: 6,
            hidden_size: 512,
            intermediate_size: 2048,
            num_heads: 8,
            num_kv_heads: 8,
            vocab_size: 51865,
            max_seq_len: 1500,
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
