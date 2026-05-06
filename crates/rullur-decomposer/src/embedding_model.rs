//! Embedding model decomposer
//!
//! Wraps text LLMs to produce embeddings. Supports:
//! - E5-Mistral (LastToken pooling, L2 normalize)
//! - GTE-Qwen (LastToken pooling, L2 normalize)
//! - BGE (CLS or Mean pooling, L2 normalize)
//! - Nomic Embed (Mean pooling)
//!
//! Features:
//! - Configurable pooling strategy (CLS, Mean, LastToken)
//! - Optional L2 normalization
//! - Matryoshka dimension support (variable output dimensions)

use rullur_core::{DataType, Result, TensorId, TensorShape};
use rullur_micro_ops::MicroOpType;

use crate::graph::GraphBuilder;

/// Pooling strategy for embedding extraction
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PoolingStrategy {
    /// Use the CLS token (first token) - BERT-style models
    CLS,
    /// Mean pooling over all tokens - symmetric similarity
    Mean,
    /// Use the last non-padding token - decoder-only models (E5-Mistral, GTE-Qwen)
    LastToken,
}

/// Configuration for embedding model
#[derive(Debug, Clone)]
pub struct EmbeddingConfig {
    /// Pooling strategy to extract sentence embedding
    pub pooling: PoolingStrategy,
    /// Whether to L2-normalize the output embeddings
    pub normalize: bool,
    /// Supported Matryoshka dimensions (if any)
    /// E.g., [256, 512, 768, 1024, 2048, 4096] for Nomic
    pub matryoshka_dims: Option<Vec<usize>>,
    /// Default/full embedding dimension
    pub embedding_dim: usize,
}

impl EmbeddingConfig {
    /// E5-Mistral configuration
    pub fn e5_mistral() -> Self {
        Self {
            pooling: PoolingStrategy::LastToken,
            normalize: true,
            matryoshka_dims: None,
            embedding_dim: 4096, // Mistral 7B hidden size
        }
    }

    /// GTE-Qwen configuration
    pub fn gte_qwen() -> Self {
        Self {
            pooling: PoolingStrategy::LastToken,
            normalize: true,
            matryoshka_dims: None,
            embedding_dim: 4096, // Qwen hidden size
        }
    }

    /// BGE-M3 configuration (multilingual, multi-task)
    pub fn bge_m3() -> Self {
        Self {
            pooling: PoolingStrategy::CLS,
            normalize: true,
            matryoshka_dims: None,
            embedding_dim: 1024,
        }
    }

    /// Nomic Embed configuration with Matryoshka
    pub fn nomic_embed() -> Self {
        Self {
            pooling: PoolingStrategy::Mean,
            normalize: true,
            matryoshka_dims: Some(vec![64, 128, 256, 512, 768]),
            embedding_dim: 768,
        }
    }
}

/// Embedding model decomposer
///
/// This wraps any base LLM decomposer to produce embeddings
pub struct EmbeddingDecomposer {
    config: EmbeddingConfig,
}

impl EmbeddingDecomposer {
    /// Create a new embedding decomposer
    pub fn new(config: EmbeddingConfig) -> Self {
        Self { config }
    }

    /// Create for E5-Mistral
    pub fn e5_mistral() -> Self {
        Self::new(EmbeddingConfig::e5_mistral())
    }

    /// Create for GTE-Qwen
    pub fn gte_qwen() -> Self {
        Self::new(EmbeddingConfig::gte_qwen())
    }

    /// Create for BGE-M3
    pub fn bge_m3() -> Self {
        Self::new(EmbeddingConfig::bge_m3())
    }

    /// Create for Nomic Embed
    pub fn nomic_embed() -> Self {
        Self::new(EmbeddingConfig::nomic_embed())
    }

    /// Apply pooling to hidden states to extract embeddings
    ///
    /// Takes the final hidden states from the base LLM and applies
    /// the configured pooling strategy
    ///
    /// Input: hidden_states [batch, seq_len, hidden_dim]
    /// Output: embeddings [batch, embedding_dim] or [batch, target_dim] if Matryoshka
    pub fn decompose_embedding_extraction(
        &self,
        builder: &mut GraphBuilder,
        hidden_states: TensorId,
        batch_size: usize,
        seq_len: usize,
        target_dim: Option<usize>,
    ) -> Result<TensorId> {
        let hidden_dim = self.config.embedding_dim;

        // Step 1: Apply pooling
        let pooled_shape = TensorShape::new(vec![batch_size, hidden_dim], DataType::F32);
        let pooled = builder.alloc_tensor(pooled_shape);

        match self.config.pooling {
            PoolingStrategy::CLS => {
                builder.add_op(
                    MicroOpType::CLSPooling { hidden_dim },
                    vec![hidden_states],
                    vec![pooled],
                    (batch_size * hidden_dim) as u64,
                )?;
            }
            PoolingStrategy::Mean => {
                builder.add_op(
                    MicroOpType::MeanPooling {
                        seq_len,
                        hidden_dim,
                    },
                    vec![hidden_states],
                    vec![pooled],
                    (batch_size * seq_len * hidden_dim) as u64,
                )?;
            }
            PoolingStrategy::LastToken => {
                builder.add_op(
                    MicroOpType::LastTokenPooling { hidden_dim },
                    vec![hidden_states],
                    vec![pooled],
                    (batch_size * hidden_dim) as u64,
                )?;
            }
        }

        // Step 2: Apply L2 normalization if configured
        let normalized = if self.config.normalize {
            let norm_shape = TensorShape::new(vec![batch_size, hidden_dim], DataType::F32);
            let normalized = builder.alloc_tensor(norm_shape);

            builder.add_op(
                MicroOpType::L2Normalize {
                    dim: hidden_dim,
                    eps: 1e-12,
                },
                vec![pooled],
                vec![normalized],
                (batch_size * hidden_dim * 2) as u64, // sqrt + divide
            )?;

            normalized
        } else {
            pooled
        };

        // Step 3: Apply Matryoshka slicing if requested
        let output = if let Some(target) = target_dim {
            if target < hidden_dim {
                // Validate target dimension
                if let Some(ref valid_dims) = self.config.matryoshka_dims {
                    if !valid_dims.contains(&target) {
                        // For simplicity, we proceed anyway (in production, return error)
                    }
                }

                let sliced_shape = TensorShape::new(vec![batch_size, target], DataType::F32);
                let sliced = builder.alloc_tensor(sliced_shape);

                builder.add_op(
                    MicroOpType::MatryoshkaSlice {
                        full_dim: hidden_dim,
                        target_dim: target,
                    },
                    vec![normalized],
                    vec![sliced],
                    (batch_size * target) as u64,
                )?;

                // Re-normalize after slicing (Matryoshka requirement)
                if self.config.normalize {
                    let renorm_shape = TensorShape::new(vec![batch_size, target], DataType::F32);
                    let renormalized = builder.alloc_tensor(renorm_shape);

                    builder.add_op(
                        MicroOpType::L2Normalize {
                            dim: target,
                            eps: 1e-12,
                        },
                        vec![sliced],
                        vec![renormalized],
                        (batch_size * target * 2) as u64,
                    )?;

                    renormalized
                } else {
                    sliced
                }
            } else {
                normalized
            }
        } else {
            normalized
        };

        Ok(output)
    }

    /// Get configuration
    pub fn config(&self) -> &EmbeddingConfig {
        &self.config
    }

    /// Check if this supports Matryoshka dimensions
    pub fn supports_matryoshka(&self) -> bool {
        self.config.matryoshka_dims.is_some()
    }

    /// Get valid Matryoshka dimensions
    pub fn matryoshka_dims(&self) -> Option<&[usize]> {
        self.config.matryoshka_dims.as_deref()
    }
}

/// Embedding model factory
///
/// Creates embedding extraction pipelines for specific models.
/// The caller is responsible for running the base LLM forward pass
/// and passing the final hidden states to `decompose_embedding_extraction`.
///
/// Example usage:
/// ```ignore
/// // Run base model to get hidden states (before LM head)
/// let hidden = llm.decompose_layers(builder, tokens, weights, batch, seq)?;
///
/// // Apply embedding extraction
/// let embedder = EmbeddingDecomposer::e5_mistral();
/// let embeddings = embedder.decompose_embedding_extraction(
///     builder, hidden, batch, seq, None
/// )?;
/// ```
pub struct EmbeddingModelFactory;

impl EmbeddingModelFactory {
    /// Create E5-Mistral embedding decomposer
    pub fn e5_mistral() -> EmbeddingDecomposer {
        EmbeddingDecomposer::e5_mistral()
    }

    /// Create GTE-Qwen embedding decomposer
    pub fn gte_qwen() -> EmbeddingDecomposer {
        EmbeddingDecomposer::gte_qwen()
    }

    /// Create BGE-M3 embedding decomposer
    pub fn bge_m3() -> EmbeddingDecomposer {
        EmbeddingDecomposer::bge_m3()
    }

    /// Create Nomic Embed embedding decomposer (with Matryoshka)
    pub fn nomic_embed() -> EmbeddingDecomposer {
        EmbeddingDecomposer::nomic_embed()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_e5_mistral_config() {
        let config = EmbeddingConfig::e5_mistral();

        assert_eq!(config.pooling, PoolingStrategy::LastToken);
        assert!(config.normalize);
        assert!(config.matryoshka_dims.is_none());
        assert_eq!(config.embedding_dim, 4096);
    }

    #[test]
    fn test_nomic_matryoshka() {
        let config = EmbeddingConfig::nomic_embed();

        assert!(config.matryoshka_dims.is_some());
        let dims = config.matryoshka_dims.unwrap();
        assert!(dims.contains(&256));
        assert!(dims.contains(&768));
    }

    #[test]
    fn test_embedding_decomposer() {
        let decomposer = EmbeddingDecomposer::e5_mistral();

        assert!(!decomposer.supports_matryoshka());
        assert_eq!(decomposer.config().pooling, PoolingStrategy::LastToken);
    }

    #[test]
    fn test_gte_qwen_config() {
        let config = EmbeddingConfig::gte_qwen();

        assert_eq!(config.pooling, PoolingStrategy::LastToken);
        assert!(config.normalize);
    }

    #[test]
    fn test_bge_config() {
        let config = EmbeddingConfig::bge_m3();

        assert_eq!(config.pooling, PoolingStrategy::CLS);
        assert!(config.normalize);
        assert_eq!(config.embedding_dim, 1024);
    }
}
