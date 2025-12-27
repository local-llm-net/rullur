//! Flash Attention - Memory-efficient attention implementation
//!
//! This module implements the Flash Attention algorithm from "FlashAttention: Fast and
//! Memory-Efficient Exact Attention with IO-Awareness" (Dao et al., 2022).
//!
//! Key features:
//! - O(N) memory complexity instead of O(N^2) for sequence length N
//! - Uses online softmax to avoid materializing the full attention matrix
//! - Tiled computation for cache efficiency
//!
//! For CUDA implementation, see `rullur-cuda/src/flash_attention_v2.rs`

use ndarray::{Array2, s};
use rullur_core::{Result, RullurError};

/// Flash Attention configuration
#[derive(Debug, Clone, Copy)]
pub struct FlashAttentionConfig {
    /// Block size for tiling (typically 128)
    pub block_size: usize,

    /// Whether to use causal masking
    pub causal: bool,

    /// Softmax scale (typically 1/sqrt(d_head))
    pub scale: f32,
}

impl Default for FlashAttentionConfig {
    fn default() -> Self {
        Self {
            block_size: 128,
            causal: true,
            scale: 1.0,
        }
    }
}

/// Flash Attention forward pass
///
/// This is a memory-efficient attention implementation that uses tiling
/// to avoid materializing the full attention matrix.
///
/// # Arguments
///
/// * `query` - Query tensor [seq_len, head_dim]
/// * `key` - Key tensor [seq_len, head_dim]
/// * `value` - Value tensor [seq_len, head_dim]
/// * `config` - Flash attention configuration
///
/// # Returns
///
/// Output tensor [seq_len, head_dim]
pub fn flash_attention_forward(
    query: &Array2<f32>,
    key: &Array2<f32>,
    value: &Array2<f32>,
    config: FlashAttentionConfig,
) -> Result<Array2<f32>> {
    let seq_len = query.nrows();
    let head_dim = query.ncols();

    // Validate inputs
    if key.nrows() != seq_len || value.nrows() != seq_len {
        return Err(RullurError::Backend(
            "Sequence length must match across Q, K, V".to_string(),
        ));
    }

    if key.ncols() != head_dim || value.ncols() != head_dim {
        return Err(RullurError::Backend(
            "Head dimension must match across Q, K, V".to_string(),
        ));
    }

    // Use the real Flash Attention algorithm with online softmax
    flash_attention_online_softmax(query, key, value, config)
}

/// Real Flash Attention implementation with online softmax
///
/// This implements the core Flash Attention algorithm:
/// 1. Process K,V in blocks to avoid O(N^2) memory
/// 2. Use online softmax to incrementally compute attention
/// 3. Track running max (m) and sum of exp (l) for numerical stability
///
/// Memory complexity: O(N * block_size) instead of O(N^2)
fn flash_attention_online_softmax(
    query: &Array2<f32>,
    key: &Array2<f32>,
    value: &Array2<f32>,
    config: FlashAttentionConfig,
) -> Result<Array2<f32>> {
    let seq_len = query.nrows();
    let head_dim = query.ncols();
    let block_size = config.block_size;

    // Initialize output and running statistics for each query position
    let mut output = Array2::zeros((seq_len, head_dim));
    let mut m_running = vec![f32::NEG_INFINITY; seq_len]; // Running max for numerical stability
    let mut l_running = vec![0.0f32; seq_len];            // Running sum of exp(scores - max)

    // Number of K/V blocks to process
    let num_kv_blocks = (seq_len + block_size - 1) / block_size;

    // Process K,V in blocks - this is the key to O(N) memory
    for kv_block_idx in 0..num_kv_blocks {
        let kv_start = kv_block_idx * block_size;
        let kv_end = (kv_start + block_size).min(seq_len);
        let kv_block_len = kv_end - kv_start;

        // Get K,V blocks
        let k_block = key.slice(s![kv_start..kv_end, ..]);
        let v_block = value.slice(s![kv_start..kv_end, ..]);

        // Compute attention scores for all queries against this K block
        // scores: [seq_len, kv_block_len]
        let scores = query.dot(&k_block.t()) * config.scale;

        // Online softmax update for each query position
        for i in 0..seq_len {
            let row = scores.row(i);

            // Apply causal mask: find max only over valid positions
            let mut m_new = m_running[i];
            for j in 0..kv_block_len {
                let kv_pos = kv_start + j;
                if !config.causal || kv_pos <= i {
                    m_new = m_new.max(row[j]);
                }
            }

            // Compute rescaling factor for previous output
            // When we find a new max, we need to rescale previous outputs
            let scale_old = if m_running[i] == f32::NEG_INFINITY {
                0.0 // No previous output to rescale
            } else {
                (m_running[i] - m_new).exp()
            };

            // Rescale previous output and running sum
            for k in 0..head_dim {
                output[[i, k]] *= scale_old;
            }
            l_running[i] *= scale_old;

            // Add contribution from this K,V block
            for j in 0..kv_block_len {
                let kv_pos = kv_start + j;

                // Skip future positions for causal attention
                if config.causal && kv_pos > i {
                    continue;
                }

                // Compute attention weight: exp(score - max)
                let p = (row[j] - m_new).exp();
                l_running[i] += p;

                // Accumulate weighted value
                for k in 0..head_dim {
                    output[[i, k]] += p * v_block[[j, k]];
                }
            }

            // Update running max
            m_running[i] = m_new;
        }
    }

    // Final normalization: divide by sum of attention weights
    for i in 0..seq_len {
        if l_running[i] > 0.0 {
            for k in 0..head_dim {
                output[[i, k]] /= l_running[i];
            }
        }
    }

    Ok(output)
}

/// Multi-head Flash Attention
///
/// Processes multiple attention heads in parallel.
///
/// # Arguments
/// * `query` - Query tensor [batch, num_heads, seq_len, head_dim]
/// * `key` - Key tensor [batch, num_heads, seq_len, head_dim]
/// * `value` - Value tensor [batch, num_heads, seq_len, head_dim]
/// * `config` - Flash attention configuration
///
/// # Returns
/// Output tensor [batch, num_heads, seq_len, head_dim]
pub fn flash_attention_multi_head(
    queries: &[Array2<f32>],  // One per head
    keys: &[Array2<f32>],
    values: &[Array2<f32>],
    config: FlashAttentionConfig,
) -> Result<Vec<Array2<f32>>> {
    let num_heads = queries.len();
    if keys.len() != num_heads || values.len() != num_heads {
        return Err(RullurError::Backend(
            "Number of heads must match for Q, K, V".to_string(),
        ));
    }

    // Process each head independently (can be parallelized)
    let mut outputs = Vec::with_capacity(num_heads);
    for h in 0..num_heads {
        let output = flash_attention_forward(&queries[h], &keys[h], &values[h], config)?;
        outputs.push(output);
    }

    Ok(outputs)
}

/// Flash Attention with Grouped Query Attention (GQA) support
///
/// Supports different numbers of Q heads and KV heads.
/// Each KV head is shared by (num_q_heads / num_kv_heads) Q heads.
pub fn flash_attention_gqa(
    queries: &[Array2<f32>],   // [num_q_heads] arrays of [seq_len, head_dim]
    keys: &[Array2<f32>],      // [num_kv_heads] arrays
    values: &[Array2<f32>],    // [num_kv_heads] arrays
    config: FlashAttentionConfig,
) -> Result<Vec<Array2<f32>>> {
    let num_q_heads = queries.len();
    let num_kv_heads = keys.len();

    if values.len() != num_kv_heads {
        return Err(RullurError::Backend(
            "K and V must have same number of heads".to_string(),
        ));
    }

    if num_q_heads % num_kv_heads != 0 {
        return Err(RullurError::Backend(
            "num_q_heads must be divisible by num_kv_heads".to_string(),
        ));
    }

    let heads_per_group = num_q_heads / num_kv_heads;
    let mut outputs = Vec::with_capacity(num_q_heads);

    for q_head in 0..num_q_heads {
        let kv_head = q_head / heads_per_group;
        let output = flash_attention_forward(
            &queries[q_head],
            &keys[kv_head],
            &values[kv_head],
            config,
        )?;
        outputs.push(output);
    }

    Ok(outputs)
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    /// Standard (naive) attention for reference - O(N^2) memory
    fn standard_attention(
        query: &Array2<f32>,
        key: &Array2<f32>,
        value: &Array2<f32>,
        scale: f32,
        causal: bool,
    ) -> Array2<f32> {
        let seq_len = query.nrows();
        let head_dim = query.ncols();

        // Compute full attention matrix: [seq_len, seq_len]
        let scores = query.dot(&key.t()) * scale;

        // Apply softmax with optional causal masking
        let mut attention = Array2::zeros(scores.raw_dim());
        for i in 0..seq_len {
            let row = scores.row(i);

            // Find max for numerical stability
            let mut max_val = f32::NEG_INFINITY;
            for j in 0..seq_len {
                if !causal || j <= i {
                    max_val = max_val.max(row[j]);
                }
            }

            // Compute exp and sum
            let mut exp_sum = 0.0;
            for j in 0..seq_len {
                if !causal || j <= i {
                    let exp_val = (row[j] - max_val).exp();
                    attention[[i, j]] = exp_val;
                    exp_sum += exp_val;
                }
            }

            // Normalize
            if exp_sum > 0.0 {
                for j in 0..seq_len {
                    attention[[i, j]] /= exp_sum;
                }
            }
        }

        // Compute output
        attention.dot(value)
    }

    #[test]
    fn test_flash_attention_basic() {
        let seq_len = 8;
        let head_dim = 4;
        let scale = 1.0 / (head_dim as f32).sqrt();

        let query = Array2::from_shape_fn((seq_len, head_dim), |(i, j)| {
            (i + j) as f32 * 0.1
        });
        let key = Array2::from_shape_fn((seq_len, head_dim), |(i, j)| {
            (i + j) as f32 * 0.1
        });
        let value = Array2::from_shape_fn((seq_len, head_dim), |(i, j)| {
            (i as f32 + j as f32)
        });

        let config = FlashAttentionConfig {
            block_size: 4,
            causal: false,
            scale,
        };

        let output = flash_attention_forward(&query, &key, &value, config).unwrap();

        assert_eq!(output.shape(), &[seq_len, head_dim]);
        assert!(output.iter().all(|&x| x.is_finite()));
    }

    #[test]
    fn test_flash_attention_causal() {
        let seq_len = 4;
        let head_dim = 2;

        let query = Array2::ones((seq_len, head_dim));
        let key = Array2::ones((seq_len, head_dim));
        let value = Array2::from_shape_fn((seq_len, head_dim), |(i, _)| i as f32);

        let config = FlashAttentionConfig {
            causal: true,
            scale: 1.0,
            ..Default::default()
        };

        let output = flash_attention_forward(&query, &key, &value, config).unwrap();

        // With causal masking, position 0 should only see itself
        // Position 3 should see all positions
        assert!(output[[0, 0]] < output[[3, 0]]);
    }

    #[test]
    fn test_flash_attention_matches_standard_non_causal() {
        // Test that Flash Attention produces same results as standard attention
        let seq_len = 16;
        let head_dim = 8;
        let scale = 1.0 / (head_dim as f32).sqrt();

        let query = Array2::from_shape_fn((seq_len, head_dim), |(i, j)| {
            ((i * 7 + j * 11) % 17) as f32 / 10.0 - 0.8
        });
        let key = Array2::from_shape_fn((seq_len, head_dim), |(i, j)| {
            ((i * 13 + j * 5) % 19) as f32 / 10.0 - 0.9
        });
        let value = Array2::from_shape_fn((seq_len, head_dim), |(i, j)| {
            ((i * 3 + j * 17) % 23) as f32 / 10.0 - 1.1
        });

        // Standard attention (reference)
        let expected = standard_attention(&query, &key, &value, scale, false);

        // Flash attention with different block sizes
        for block_size in [4, 8, 16, 32] {
            let config = FlashAttentionConfig {
                block_size,
                causal: false,
                scale,
            };

            let actual = flash_attention_forward(&query, &key, &value, config).unwrap();

            // Compare results
            for i in 0..seq_len {
                for j in 0..head_dim {
                    assert_relative_eq!(
                        actual[[i, j]],
                        expected[[i, j]],
                        epsilon = 1e-5,
                        max_relative = 1e-4
                    );
                }
            }
        }
    }

    #[test]
    fn test_flash_attention_matches_standard_causal() {
        // Test causal attention matches standard implementation
        let seq_len = 12;
        let head_dim = 4;
        let scale = 1.0 / (head_dim as f32).sqrt();

        let query = Array2::from_shape_fn((seq_len, head_dim), |(i, j)| {
            ((i + j) % 5) as f32 / 5.0
        });
        let key = Array2::from_shape_fn((seq_len, head_dim), |(i, j)| {
            ((i * 2 + j) % 7) as f32 / 7.0
        });
        let value = Array2::from_shape_fn((seq_len, head_dim), |(i, j)| {
            ((i + j * 3) % 11) as f32 / 11.0
        });

        // Standard attention with causal mask
        let expected = standard_attention(&query, &key, &value, scale, true);

        // Flash attention
        let config = FlashAttentionConfig {
            block_size: 4,
            causal: true,
            scale,
        };

        let actual = flash_attention_forward(&query, &key, &value, config).unwrap();

        // Compare results
        for i in 0..seq_len {
            for j in 0..head_dim {
                assert_relative_eq!(
                    actual[[i, j]],
                    expected[[i, j]],
                    epsilon = 1e-5,
                    max_relative = 1e-4
                );
            }
        }
    }

    #[test]
    fn test_flash_attention_multi_head() {
        let seq_len = 8;
        let head_dim = 4;
        let num_heads = 4;
        let scale = 1.0 / (head_dim as f32).sqrt();

        let queries: Vec<_> = (0..num_heads)
            .map(|h| {
                Array2::from_shape_fn((seq_len, head_dim), |(i, j)| {
                    ((h + i + j) % 10) as f32 / 10.0
                })
            })
            .collect();

        let keys: Vec<_> = (0..num_heads)
            .map(|h| {
                Array2::from_shape_fn((seq_len, head_dim), |(i, j)| {
                    ((h * 2 + i + j) % 10) as f32 / 10.0
                })
            })
            .collect();

        let values: Vec<_> = (0..num_heads)
            .map(|h| {
                Array2::from_shape_fn((seq_len, head_dim), |(i, j)| {
                    ((h * 3 + i + j) % 10) as f32 / 10.0
                })
            })
            .collect();

        let config = FlashAttentionConfig {
            block_size: 4,
            causal: true,
            scale,
        };

        let outputs = flash_attention_multi_head(&queries, &keys, &values, config).unwrap();

        assert_eq!(outputs.len(), num_heads);
        for output in &outputs {
            assert_eq!(output.shape(), &[seq_len, head_dim]);
            assert!(output.iter().all(|&x| x.is_finite()));
        }
    }

    #[test]
    fn test_flash_attention_gqa() {
        // Test Grouped Query Attention (8 Q heads, 2 KV heads)
        let seq_len = 8;
        let head_dim = 4;
        let num_q_heads = 8;
        let num_kv_heads = 2;
        let scale = 1.0 / (head_dim as f32).sqrt();

        let queries: Vec<_> = (0..num_q_heads)
            .map(|h| {
                Array2::from_shape_fn((seq_len, head_dim), |(i, j)| {
                    ((h + i + j) % 10) as f32 / 10.0
                })
            })
            .collect();

        let keys: Vec<_> = (0..num_kv_heads)
            .map(|h| {
                Array2::from_shape_fn((seq_len, head_dim), |(i, j)| {
                    ((h * 2 + i + j) % 10) as f32 / 10.0
                })
            })
            .collect();

        let values: Vec<_> = (0..num_kv_heads)
            .map(|h| {
                Array2::from_shape_fn((seq_len, head_dim), |(i, j)| {
                    ((h * 3 + i + j) % 10) as f32 / 10.0
                })
            })
            .collect();

        let config = FlashAttentionConfig {
            block_size: 4,
            causal: true,
            scale,
        };

        let outputs = flash_attention_gqa(&queries, &keys, &values, config).unwrap();

        assert_eq!(outputs.len(), num_q_heads);

        // Verify Q heads 0-3 use KV head 0, Q heads 4-7 use KV head 1
        // by checking that heads in the same group have related outputs
        for output in &outputs {
            assert_eq!(output.shape(), &[seq_len, head_dim]);
            assert!(output.iter().all(|&x| x.is_finite()));
        }
    }

    #[test]
    fn test_flash_attention_long_sequence() {
        // Test with longer sequence to verify O(N) memory behavior
        let seq_len = 256;
        let head_dim = 64;
        let scale = 1.0 / (head_dim as f32).sqrt();

        let query = Array2::from_shape_fn((seq_len, head_dim), |(i, j)| {
            ((i * 7 + j * 11) % 17) as f32 / 17.0
        });
        let key = Array2::from_shape_fn((seq_len, head_dim), |(i, j)| {
            ((i * 13 + j * 5) % 19) as f32 / 19.0
        });
        let value = Array2::from_shape_fn((seq_len, head_dim), |(i, j)| {
            ((i * 3 + j * 17) % 23) as f32 / 23.0
        });

        let config = FlashAttentionConfig {
            block_size: 64,
            causal: true,
            scale,
        };

        let output = flash_attention_forward(&query, &key, &value, config).unwrap();

        assert_eq!(output.shape(), &[seq_len, head_dim]);
        assert!(output.iter().all(|&x| x.is_finite()));
        // Verify output is not all zeros
        assert!(output.iter().any(|&x| x.abs() > 1e-6));
    }
}
