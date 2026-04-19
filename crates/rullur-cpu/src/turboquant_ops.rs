//! TurboQuant CPU Operations
//!
//! CPU implementations of TurboQuant KV cache compression operations.
//! Implements quantize, dequantize, and fused attention GEMM.

use ndarray::{Array2, ArrayView2, ArrayViewMut2};
use rullur_core::{
    Result, RullurError, TurboQuantBits, TurboQuantCache, TurboQuantCodebook, TurboQuantConfig,
    TurboQuantRotation,
};

/// CPU TurboQuant quantizer
///
/// Wraps the core TurboQuant algorithm for use as a CPU backend operation.
pub struct CpuTurboQuant {
    config: TurboQuantConfig,
    codebook: TurboQuantCodebook,
    rotation: TurboQuantRotation,
}

impl CpuTurboQuant {
    /// Create a new CPU TurboQuant quantizer
    pub fn new(config: TurboQuantConfig) -> Self {
        let dim = config.dim;
        let seed = config.seed.unwrap_or(42);
        let codebook = TurboQuantCodebook::compute(config.bits.bits(), dim);
        let rotation = TurboQuantRotation::generate(dim, seed);

        Self {
            config,
            codebook,
            rotation,
        }
    }

    /// Quantize a batch of KV vectors
    ///
    /// # Arguments
    /// * `vectors` - Input vectors [seq_len, dim] in FP32
    ///
    /// # Returns
    /// Tuple of (quantized_indices, per_vector_norms)
    pub fn quantize_kv(&self, vectors: &[f32], seq_len: usize) -> Result<(Vec<u8>, Vec<f32>)> {
        let dim = self.config.dim;

        if vectors.len() != seq_len * dim {
            return Err(RullurError::InvalidRequest(format!(
                "Vector buffer size {} doesn't match expected {} ({} x {})",
                vectors.len(),
                seq_len * dim,
                seq_len,
                dim
            )));
        }

        let mut norms = Vec::with_capacity(seq_len);
        let mut normalized = vec![0.0f32; seq_len * dim];

        for t in 0..seq_len {
            let mut norm = 0.0f32;
            for j in 0..dim {
                norm += vectors[t * dim + j] * vectors[t * dim + j];
            }
            norm = norm.sqrt();
            norms.push(norm);

            let inv_norm = if norm > 1e-10 { 1.0 / norm } else { 0.0 };
            for j in 0..dim {
                normalized[t * dim + j] = vectors[t * dim + j] * inv_norm;
            }
        }

        let rotated = self.rotation.rotate(&normalized, seq_len);

        let codebook_size = self.config.bits.codebook_size();
        let indices = self.quantize_to_indices(&rotated, seq_len, codebook_size);

        Ok((indices, norms))
    }

    /// Dequantize a batch of KV vectors
    ///
    /// # Arguments
    /// * `indices` - Quantized indices [seq_len, dim]
    /// * `norms` - Per-vector norms [seq_len]
    /// * `seq_len` - Number of vectors
    ///
    /// # Returns
    /// Dequantized vectors [seq_len, dim]
    pub fn dequantize_kv(&self, indices: &[u8], norms: &[f32], seq_len: usize) -> Result<Vec<f32>> {
        let dim = self.config.dim;
        let levels = &self.codebook.levels;

        if indices.len() != seq_len * dim {
            return Err(RullurError::InvalidRequest(format!(
                "Indices length {} doesn't match expected {}",
                indices.len(),
                seq_len * dim
            )));
        }

        if norms.len() != seq_len {
            return Err(RullurError::InvalidRequest(format!(
                "Norms length {} doesn't match expected {}",
                norms.len(),
                seq_len
            )));
        }

        let mut rotated = vec![0.0f32; seq_len * dim];
        for t in 0..seq_len {
            for j in 0..dim {
                let idx = indices[t * dim + j] as usize;
                rotated[t * dim + j] = levels.get(idx).copied().unwrap_or(0.0);
            }
        }

        let dequantized = self.rotation.rotate_inverse(&rotated, seq_len);

        let mut output = vec![0.0f32; seq_len * dim];
        for t in 0..seq_len {
            for j in 0..dim {
                output[t * dim + j] = dequantized[t * dim + j] * norms[t];
            }
        }

        Ok(output)
    }

    /// Fused TurboQuant attention: Q @ TqDequantize(K)
    ///
    /// Computes attention scores directly from compressed KV cache
    /// without materializing the full dequantized key/value matrices.
    ///
    /// # Arguments
    /// * `query` - Query vectors [num_queries, dim]
    /// * `k_indices` - Compressed key indices [seq_len, dim]
    /// * `k_norms` - Key norms [seq_len]
    ///
    /// # Returns
    /// Attention scores [num_queries, seq_len]
    pub fn fused_attention_qk(
        &self,
        query: ArrayView2<f32>,
        k_indices: &[u8],
        k_norms: &[f32],
    ) -> Result<Array2<f32>> {
        let (num_queries, dim) = query.dim();
        let seq_len = k_norms.len();
        let levels = &self.codebook.levels;

        let mut output = Array2::zeros((num_queries, seq_len));

        for q in 0..num_queries {
            for t in 0..seq_len {
                let mut score = 0.0f32;

                for j in 0..dim {
                    let idx = k_indices[t * dim + j] as usize;
                    let k_rotated_val = levels.get(idx).copied().unwrap_or(0.0);
                    score += query[[q, j]] * k_rotated_val;
                }

                output[[q, t]] = score * k_norms[t];
            }
        }

        Ok(output)
    }

    /// Fused TurboQuant value retrieval: TqDequantize(V)^T @ attention_weights
    ///
    /// Retrieves values from compressed cache weighted by attention scores.
    ///
    /// # Arguments
    /// * `attn_weights` - Attention weights [num_queries, seq_len]
    /// * `v_indices` - Compressed value indices [seq_len, dim]
    /// * `v_norms` - Value norms [seq_len]
    ///
    /// # Returns
    /// Output vectors [num_queries, dim]
    pub fn fused_attention_v(
        &self,
        attn_weights: ArrayView2<f32>,
        v_indices: &[u8],
        v_norms: &[f32],
    ) -> Result<Array2<f32>> {
        let (num_queries, seq_len) = attn_weights.dim();
        let dim = self.config.dim;
        let levels = &self.codebook.levels;

        let mut output = Array2::zeros((num_queries, dim));

        for q in 0..num_queries {
            for j in 0..dim {
                let mut sum = 0.0f32;

                for t in 0..seq_len {
                    let idx = v_indices[t * dim + j] as usize;
                    let v_rotated_val = levels.get(idx).copied().unwrap_or(0.0);
                    sum += attn_weights[[q, t]] * v_rotated_val * v_norms[t];
                }

                output[[q, j]] = sum;
            }
        }

        Ok(output)
    }

    /// Quantize rotated vectors to codebook indices
    fn quantize_to_indices(
        &self,
        rotated: &[f32],
        num_vectors: usize,
        codebook_size: usize,
    ) -> Vec<u8> {
        let dim = self.config.dim;
        let levels = &self.codebook.levels;
        let mut indices = Vec::with_capacity(num_vectors * dim);

        for v in 0..num_vectors {
            for j in 0..dim {
                let val = rotated[v * dim + j];
                let mut best_idx = 0u8;
                let mut best_dist = (val - levels[0]).abs();
                for (idx, &level) in levels.iter().enumerate().take(codebook_size) {
                    let dist = (val - level).abs();
                    if dist < best_dist {
                        best_dist = dist;
                        best_idx = idx as u8;
                    }
                }
                indices.push(best_idx);
            }
        }

        indices
    }

    /// Get reference to the codebook
    pub fn codebook(&self) -> &TurboQuantCodebook {
        &self.codebook
    }

    /// Get reference to the rotation matrix
    pub fn rotation(&self) -> &TurboQuantRotation {
        &self.rotation
    }

    /// Get reference to the config
    pub fn config(&self) -> &TurboQuantConfig {
        &self.config
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_cpu_turboquant_quantize_dequantize() {
        let config = TurboQuantConfig {
            bits: TurboQuantBits::Bits4,
            dim: 16,
            residual_window: 4,
            seed: Some(42),
            mse_optimal: true,
        };

        let tq = CpuTurboQuant::new(config);

        let vectors: Vec<f32> = (0..32).map(|i| (i as f32 * 0.1).sin()).collect();

        let (indices, norms) = tq.quantize_kv(&vectors, 2).unwrap();
        assert_eq!(indices.len(), 2 * 16);
        assert_eq!(norms.len(), 2);

        let reconstructed = tq.dequantize_kv(&indices, &norms, 2).unwrap();
        assert_eq!(reconstructed.len(), 32);

        for i in 0..32 {
            assert!(reconstructed[i].is_finite(), "Non-finite value at {}", i);
        }
    }

    #[test]
    fn test_fused_attention_qk() {
        let config = TurboQuantConfig {
            bits: TurboQuantBits::Bits4,
            dim: 8,
            residual_window: 4,
            seed: Some(42),
            mse_optimal: true,
        };

        let tq = CpuTurboQuant::new(config);

        let k_vectors: Vec<f32> = (0..16).map(|i| (i as f32 * 0.1).cos()).collect();
        let (k_indices, k_norms) = tq.quantize_kv(&k_vectors, 2).unwrap();

        let query = Array2::from_shape_vec((1, 8), vec![1.0; 8]).unwrap();

        let scores = tq
            .fused_attention_qk(query.view(), &k_indices, &k_norms)
            .unwrap();
        assert_eq!(scores.shape(), &[1, 2]);

        for i in 0..2 {
            assert!(
                scores[[0, i]].is_finite(),
                "Non-finite attention score at {}",
                i
            );
        }
    }

    #[test]
    fn test_3bit_quantization() {
        let config = TurboQuantConfig {
            bits: TurboQuantBits::Bits3,
            dim: 16,
            residual_window: 4,
            seed: Some(42),
            mse_optimal: true,
        };

        let tq = CpuTurboQuant::new(config);

        let vectors: Vec<f32> = (0..32).map(|i| (i as f32 * 0.1).sin()).collect();
        let (indices, norms) = tq.quantize_kv(&vectors, 2).unwrap();

        // 3-bit codebook has 8 entries, indices should be 0-7
        for &idx in &indices {
            assert!(idx < 8, "Index {} exceeds 3-bit range", idx);
        }

        let reconstructed = tq.dequantize_kv(&indices, &norms, 2).unwrap();
        for i in 0..32 {
            assert!(reconstructed[i].is_finite(), "Non-finite value at {}", i);
        }
    }
}
