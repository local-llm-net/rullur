//! Model metadata definitions

use serde::{Deserialize, Serialize};

/// Model metadata containing architecture and configuration
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ModelMetadata {
    /// Model architecture type
    pub architecture: ModelArchitecture,

    /// Number of transformer layers
    pub num_layers: usize,

    /// Hidden dimension size
    pub hidden_size: usize,

    /// Intermediate/FFN dimension size
    pub intermediate_size: usize,

    /// Number of attention heads
    pub num_heads: usize,

    /// Number of key-value heads (for GQA)
    pub num_kv_heads: usize,

    /// Vocabulary size
    pub vocab_size: usize,

    /// Maximum sequence length
    pub max_seq_len: usize,

    /// RoPE theta parameter
    pub rope_theta: f32,

    /// RMS norm epsilon
    pub rms_norm_eps: f32,

    /// Sliding window size for local attention (Mistral-specific)
    /// None means full attention
    #[serde(default)]
    pub sliding_window: Option<usize>,

    /// Number of experts for MoE models (Mixtral-specific)
    /// None means dense model (not MoE)
    #[serde(default)]
    pub num_experts: Option<usize>,

    /// Number of experts activated per token (top-k routing)
    /// Defaults to 2 for Mixtral
    #[serde(default)]
    pub num_experts_per_token: Option<usize>,
}

/// Supported model architectures
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum ModelArchitecture {
    /// LLaMA and LLaMA-2
    Llama,
    /// Mistral
    Mistral,
    /// Mixtral (MoE)
    Mixtral,
    /// Phi
    Phi,
    /// Gemma
    Gemma,
    /// Qwen
    Qwen,
}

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
        }
    }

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
            num_kv_heads: 8, // GQA
            vocab_size: 32768, // Extended vocab
            max_seq_len: 32768,
            rope_theta: 1000000.0, // Extended RoPE theta
            rms_norm_eps: 1e-5,
            sliding_window: Some(4096),
            num_experts: None,
            num_experts_per_token: None,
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
        }
    }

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
        }
    }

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
            num_kv_heads: 1, // Multi-Query Attention (MQA)
            vocab_size: 256000, // Large vocab
            max_seq_len: 8192,
            rope_theta: 10000.0,
            rms_norm_eps: 1e-6,
            sliding_window: None,
            num_experts: None,
            num_experts_per_token: None,
        }
    }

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
        }
    }

    /// Get the head dimension
    pub fn head_dim(&self) -> usize {
        self.hidden_size / self.num_heads
    }

    /// Check if this model uses Grouped Query Attention
    pub fn uses_gqa(&self) -> bool {
        self.num_kv_heads < self.num_heads
    }

    /// Get KV head dimension for GQA
    pub fn kv_head_dim(&self) -> usize {
        self.hidden_size / self.num_heads
    }

    /// Check if this model uses sliding window attention
    pub fn uses_sliding_window(&self) -> bool {
        self.sliding_window.is_some()
    }

    /// Get sliding window size (returns max_seq_len if no sliding window)
    pub fn get_attention_window(&self) -> usize {
        self.sliding_window.unwrap_or(self.max_seq_len)
    }

    /// Check if this model is a Mixture of Experts (MoE) model
    pub fn is_moe(&self) -> bool {
        self.num_experts.is_some() && self.num_experts.unwrap() > 1
    }

    /// Get number of experts (returns 1 for dense models)
    pub fn get_num_experts(&self) -> usize {
        self.num_experts.unwrap_or(1)
    }

    /// Get number of experts activated per token (top-k)
    pub fn get_experts_per_token(&self) -> usize {
        self.num_experts_per_token.unwrap_or(1)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_llama2_7b_metadata() {
        let meta = ModelMetadata::llama2_7b();
        assert_eq!(meta.architecture, ModelArchitecture::Llama);
        assert_eq!(meta.num_layers, 32);
        assert_eq!(meta.hidden_size, 4096);
        assert_eq!(meta.head_dim(), 128);
        assert!(!meta.uses_gqa());
    }

    #[test]
    fn test_llama2_70b_metadata() {
        let meta = ModelMetadata::llama2_70b();
        assert_eq!(meta.num_layers, 80);
        assert_eq!(meta.hidden_size, 8192);
        assert_eq!(meta.num_kv_heads, 8);
        assert!(meta.uses_gqa());
        assert_eq!(meta.head_dim(), 128);
    }

    #[test]
    fn test_serialization() {
        let meta = ModelMetadata::llama2_7b();
        let json = serde_json::to_string(&meta).unwrap();
        let deserialized: ModelMetadata = serde_json::from_str(&json).unwrap();
        assert_eq!(meta.architecture, deserialized.architecture);
        assert_eq!(meta.num_layers, deserialized.num_layers);
    }
}
