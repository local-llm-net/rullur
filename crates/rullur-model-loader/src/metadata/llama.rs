//! Architecture-family metadata constructors.
//!
//! Split out of `metadata.rs` for organization. All constructors
//! attach to `ModelMetadata` via additional `impl` blocks; call sites
//! are unchanged.

use super::{ModelArchitecture, ModelMetadata};

impl ModelMetadata {
    /// Create metadata for Llama-2 7B
    pub fn llama2_7b() -> Self {
        Self {
            architecture: ModelArchitecture::Llama,
            num_layers: 32,
            hidden_size: 4096,
            intermediate_size: 11008,
            num_heads: 32,
            num_kv_heads: 32, // MHA
            vocab_size: 32000,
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

    /// Create metadata for Llama-2 13B
    pub fn llama2_13b() -> Self {
        Self {
            architecture: ModelArchitecture::Llama,
            num_layers: 40,
            hidden_size: 5120,
            intermediate_size: 13824,
            num_heads: 40,
            num_kv_heads: 40,
            vocab_size: 32000,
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

    /// Create metadata for Llama-2 70B
    pub fn llama2_70b() -> Self {
        Self {
            architecture: ModelArchitecture::Llama,
            num_layers: 80,
            hidden_size: 8192,
            intermediate_size: 28672,
            num_heads: 64,
            num_kv_heads: 8, // GQA
            vocab_size: 32000,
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

    /// Create metadata for LLaMA-3 8B
    ///
    /// LLaMA-3 features:
    /// - Extended vocabulary (128K tokens)
    /// - Extended RoPE theta (500K)
    /// - GQA for all sizes
    /// - 8K default context (extendable to 128K)
    pub fn llama3_8b() -> Self {
        Self {
            architecture: ModelArchitecture::Llama3,
            num_layers: 32,
            hidden_size: 4096,
            intermediate_size: 14336,
            num_heads: 32,
            num_kv_heads: 8,    // GQA
            vocab_size: 128256, // Extended vocab
            max_seq_len: 8192,
            rope_theta: 500000.0, // Extended RoPE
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

    /// Create metadata for LLaMA-3 70B
    pub fn llama3_70b() -> Self {
        Self {
            architecture: ModelArchitecture::Llama3,
            num_layers: 80,
            hidden_size: 8192,
            intermediate_size: 28672,
            num_heads: 64,
            num_kv_heads: 8, // GQA
            vocab_size: 128256,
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

    /// Create metadata for LLaMA-3.1 8B (extended context)
    pub fn llama3_1_8b() -> Self {
        Self {
            architecture: ModelArchitecture::Llama3,
            num_layers: 32,
            hidden_size: 4096,
            intermediate_size: 14336,
            num_heads: 32,
            num_kv_heads: 8,
            vocab_size: 128256,
            max_seq_len: 131072, // 128K context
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

    /// Create metadata for LLaMA-3.1 70B
    pub fn llama3_1_70b() -> Self {
        Self {
            architecture: ModelArchitecture::Llama3,
            num_layers: 80,
            hidden_size: 8192,
            intermediate_size: 28672,
            num_heads: 64,
            num_kv_heads: 8,
            vocab_size: 128256,
            max_seq_len: 131072,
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

    /// Create metadata for LLaMA-3.1 405B
    pub fn llama3_1_405b() -> Self {
        Self {
            architecture: ModelArchitecture::Llama3,
            num_layers: 126,
            hidden_size: 16384,
            intermediate_size: 53248,
            num_heads: 128,
            num_kv_heads: 8,
            vocab_size: 128256,
            max_seq_len: 131072,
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

    /// Create metadata for CodeLlama 7B
    ///
    /// CodeLlama features:
    /// - Based on LLaMA-2 with extended context (16K)
    /// - High RoPE theta (1M) for long context
    /// - Infilling capability
    pub fn codellama_7b() -> Self {
        Self {
            architecture: ModelArchitecture::CodeLlama,
            num_layers: 32,
            hidden_size: 4096,
            intermediate_size: 11008,
            num_heads: 32,
            num_kv_heads: 32,
            vocab_size: 32016,     // Slightly extended for code tokens
            max_seq_len: 16384,    // 16K context
            rope_theta: 1000000.0, // 1M for extended context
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

    /// Create metadata for CodeLlama 13B
    pub fn codellama_13b() -> Self {
        Self {
            architecture: ModelArchitecture::CodeLlama,
            num_layers: 40,
            hidden_size: 5120,
            intermediate_size: 13824,
            num_heads: 40,
            num_kv_heads: 40,
            vocab_size: 32016,
            max_seq_len: 16384,
            rope_theta: 1000000.0,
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

    /// Create metadata for CodeLlama 34B
    pub fn codellama_34b() -> Self {
        Self {
            architecture: ModelArchitecture::CodeLlama,
            num_layers: 48,
            hidden_size: 8192,
            intermediate_size: 22016,
            num_heads: 64,
            num_kv_heads: 8, // GQA
            vocab_size: 32016,
            max_seq_len: 16384,
            rope_theta: 1000000.0,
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

    /// Create metadata for Llama-4 Scout (109B total, 17B active)
    ///
    /// Llama-4 uses MoE with 128 experts, 16 active per token
    pub fn llama4_scout() -> Self {
        Self {
            architecture: ModelArchitecture::Llama4,
            num_layers: 48,
            hidden_size: 5120,
            intermediate_size: 17408,
            num_heads: 40,
            num_kv_heads: 8,
            vocab_size: 202048,
            max_seq_len: 1048576,
            rope_theta: 500000.0,
            rms_norm_eps: 1e-5,
            sliding_window: None,
            num_experts: Some(128),
            num_experts_per_token: Some(16),
            kv_lora_rank: None,
            q_lora_rank: None,
            num_shared_experts: Some(1),
            first_moe_layer: Some(0),
            routed_scaling_factor: Some(0.5),
            rope_head_dim: None,
            tie_word_embeddings: false,
            has_attention_bias: false,
            eos_token_id: None,
        }
    }
}
