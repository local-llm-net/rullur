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
