//! Paged Attention Kernel
//!
//! Computes attention using paged KV cache. This enables:
//! - Dynamic batching with variable sequence lengths
//! - Efficient memory utilization through block-based allocation
//! - High throughput serving with continuous batching
//!
//! Based on vLLM's PagedAttention: https://arxiv.org/abs/2309.06180

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

use ndarray::{s, Array3, ArrayView3, ArrayViewMut3};

/// Block table entry: physical block index
pub type BlockId = usize;

/// Block table: maps logical blocks to physical blocks for a request
pub type BlockTable = Vec<BlockId>;

/// Configuration for paged attention
#[derive(Debug, Clone)]
pub struct PagedAttentionConfig {
    /// Block size in tokens
    pub block_size: usize,
    /// Number of attention heads
    pub num_heads: usize,
    /// Number of KV heads (for GQA)
    pub num_kv_heads: usize,
    /// Head dimension
    pub head_dim: usize,
    /// Attention scale (1/sqrt(head_dim))
    pub scale: f32,
}

impl PagedAttentionConfig {
    pub fn new(num_heads: usize, num_kv_heads: usize, head_dim: usize, block_size: usize) -> Self {
        Self {
            block_size,
            num_heads,
            num_kv_heads,
            head_dim,
            scale: 1.0 / (head_dim as f32).sqrt(),
        }
    }
}

/// Paged Attention forward pass
///
/// Computes attention over paged KV cache, supporting variable-length sequences
/// in a batched manner.
///
/// # Arguments
///
/// * `query` - Query tensor [batch, num_heads, head_dim]
/// * `key_cache` - Physical key cache [num_blocks, block_size, num_kv_heads * head_dim]
/// * `value_cache` - Physical value cache [num_blocks, block_size, num_kv_heads * head_dim]
/// * `block_tables` - Block tables for each request in batch
/// * `seq_lens` - Sequence lengths for each request
/// * `config` - Paged attention configuration
///
/// # Returns
///
/// Output tensor [batch, num_heads, head_dim]
pub fn paged_attention_forward(
    query: ArrayView3<f32>,
    key_cache: ArrayView3<f32>,
    value_cache: ArrayView3<f32>,
    block_tables: &[BlockTable],
    seq_lens: &[usize],
    config: &PagedAttentionConfig,
) -> Array3<f32> {
    let batch_size = query.shape()[0];
    let num_heads = config.num_heads;
    let head_dim = config.head_dim;
    let num_kv_heads = config.num_kv_heads;
    let _heads_per_kv = num_heads / num_kv_heads;

    let mut output = Array3::zeros((batch_size, num_heads, head_dim));

    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx2") && is_x86_feature_detected!("fma") {
            unsafe {
                paged_attention_avx2(
                    query,
                    key_cache,
                    value_cache,
                    block_tables,
                    seq_lens,
                    config,
                    output.view_mut(),
                );
            }
            return output;
        }
    }

    // Scalar fallback
    paged_attention_scalar(
        query,
        key_cache,
        value_cache,
        block_tables,
        seq_lens,
        config,
        output.view_mut(),
    );

    output
}

/// Scalar implementation of paged attention
fn paged_attention_scalar(
    query: ArrayView3<f32>,
    key_cache: ArrayView3<f32>,
    value_cache: ArrayView3<f32>,
    block_tables: &[BlockTable],
    seq_lens: &[usize],
    config: &PagedAttentionConfig,
    mut output: ArrayViewMut3<f32>,
) {
    let num_heads = config.num_heads;
    let head_dim = config.head_dim;
    let num_kv_heads = config.num_kv_heads;
    let heads_per_kv = num_heads / num_kv_heads;
    let block_size = config.block_size;
    let scale = config.scale;

    for (req_idx, (block_table, &seq_len)) in block_tables.iter().zip(seq_lens.iter()).enumerate() {
        for head in 0..num_heads {
            let kv_head = head / heads_per_kv;

            // Online softmax variables
            let mut m = f32::NEG_INFINITY;
            let mut l = 0.0f32;
            let mut acc = vec![0.0f32; head_dim];

            // Process each token in the sequence
            for token_idx in 0..seq_len {
                let block_idx = token_idx / block_size;
                let block_offset = token_idx % block_size;

                if block_idx >= block_table.len() {
                    break;
                }

                let physical_block = block_table[block_idx];

                // Compute Q @ K^T for this position
                let mut score = 0.0f32;
                for d in 0..head_dim {
                    let q_val = query[[req_idx, head, d]];
                    let k_idx = kv_head * head_dim + d;
                    let k_val = key_cache[[physical_block, block_offset, k_idx]];
                    score += q_val * k_val;
                }
                score *= scale;

                // Online softmax update
                let m_new = m.max(score);
                let exp_old = (m - m_new).exp();
                let exp_new = (score - m_new).exp();

                // Rescale existing accumulator
                for item in acc.iter_mut().take(head_dim) {
                    *item *= exp_old;
                }
                l = l * exp_old + exp_new;

                // Add contribution from this position
                for (d, item) in acc.iter_mut().enumerate().take(head_dim) {
                    let v_idx = kv_head * head_dim + d;
                    let v_val = value_cache[[physical_block, block_offset, v_idx]];
                    *item += exp_new * v_val;
                }

                m = m_new;
            }

            // Normalize and store output
            if l > 0.0 {
                for d in 0..head_dim {
                    output[[req_idx, head, d]] = acc[d] / l;
                }
            }
        }
    }
}

/// AVX2 optimized paged attention
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2", enable = "fma")]
unsafe fn paged_attention_avx2(
    query: ArrayView3<f32>,
    key_cache: ArrayView3<f32>,
    value_cache: ArrayView3<f32>,
    block_tables: &[BlockTable],
    seq_lens: &[usize],
    config: &PagedAttentionConfig,
    mut output: ArrayViewMut3<f32>,
) {
    let num_heads = config.num_heads;
    let head_dim = config.head_dim;
    let num_kv_heads = config.num_kv_heads;
    let heads_per_kv = num_heads / num_kv_heads;
    let block_size = config.block_size;
    let scale = config.scale;
    let _scale_vec = _mm256_set1_ps(scale);

    for (req_idx, (block_table, &seq_len)) in block_tables.iter().zip(seq_lens.iter()).enumerate() {
        for head in 0..num_heads {
            let kv_head = head / heads_per_kv;

            // Online softmax variables
            let mut m = f32::NEG_INFINITY;
            let mut l = 0.0f32;
            let mut acc = vec![0.0f32; head_dim];

            // Process each token
            for token_idx in 0..seq_len {
                let block_idx = token_idx / block_size;
                let block_offset = token_idx % block_size;

                if block_idx >= block_table.len() {
                    break;
                }

                let physical_block = block_table[block_idx];

                // Compute Q @ K^T with SIMD
                let mut score_vec = _mm256_setzero_ps();
                let mut d = 0;

                while d + 8 <= head_dim {
                    let q_vec = _mm256_loadu_ps(&query[[req_idx, head, d]] as *const f32);
                    let k_idx = kv_head * head_dim + d;
                    let k_vec = _mm256_loadu_ps(
                        &key_cache[[physical_block, block_offset, k_idx]] as *const f32,
                    );
                    score_vec = _mm256_fmadd_ps(q_vec, k_vec, score_vec);
                    d += 8;
                }

                // Horizontal sum
                let mut score = horizontal_sum_avx2(score_vec);

                // Handle remaining elements
                while d < head_dim {
                    let q_val = query[[req_idx, head, d]];
                    let k_idx = kv_head * head_dim + d;
                    let k_val = key_cache[[physical_block, block_offset, k_idx]];
                    score += q_val * k_val;
                    d += 1;
                }

                score *= scale;

                // Online softmax update
                let m_new = m.max(score);
                let exp_old = (m - m_new).exp();
                let exp_new = (score - m_new).exp();

                // Rescale and add contribution with SIMD
                let exp_old_vec = _mm256_set1_ps(exp_old);
                let exp_new_vec = _mm256_set1_ps(exp_new);

                d = 0;
                while d + 8 <= head_dim {
                    let acc_vec = _mm256_loadu_ps(acc.as_ptr().add(d));
                    let v_idx = kv_head * head_dim + d;
                    let v_vec = _mm256_loadu_ps(
                        &value_cache[[physical_block, block_offset, v_idx]] as *const f32,
                    );

                    // acc = acc * exp_old + v * exp_new
                    let scaled_acc = _mm256_mul_ps(acc_vec, exp_old_vec);
                    let scaled_v = _mm256_mul_ps(v_vec, exp_new_vec);
                    let new_acc = _mm256_add_ps(scaled_acc, scaled_v);

                    _mm256_storeu_ps(acc.as_mut_ptr().add(d), new_acc);
                    d += 8;
                }

                // Handle remaining
                while d < head_dim {
                    acc[d] = acc[d] * exp_old
                        + value_cache[[physical_block, block_offset, kv_head * head_dim + d]]
                            * exp_new;
                    d += 1;
                }

                l = l * exp_old + exp_new;
                m = m_new;
            }

            // Normalize and store with SIMD
            if l > 0.0 {
                let inv_l = _mm256_set1_ps(1.0 / l);
                let mut d = 0;

                while d + 8 <= head_dim {
                    let acc_vec = _mm256_loadu_ps(acc.as_ptr().add(d));
                    let out_vec = _mm256_mul_ps(acc_vec, inv_l);
                    _mm256_storeu_ps(&mut output[[req_idx, head, d]] as *mut f32, out_vec);
                    d += 8;
                }

                while d < head_dim {
                    output[[req_idx, head, d]] = acc[d] / l;
                    d += 1;
                }
            }
        }
    }
}

/// Horizontal sum of AVX2 vector
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
#[inline]
unsafe fn horizontal_sum_avx2(vec: __m256) -> f32 {
    let low128 = _mm256_castps256_ps128(vec);
    let high128 = _mm256_extractf128_ps(vec, 1);
    let sum128 = _mm_add_ps(low128, high128);

    let mut temp = [0.0f32; 4];
    _mm_storeu_ps(temp.as_mut_ptr(), sum128);
    temp[0] + temp[1] + temp[2] + temp[3]
}

/// Batched paged attention for multi-head attention
///
/// Processes multiple requests in a single batch with different sequence lengths.
///
/// # Arguments
///
/// * `queries` - Queries for each request [num_requests, num_heads, head_dim]
/// * `key_cache` - Physical key cache [num_blocks, block_size, num_kv_heads * head_dim]
/// * `value_cache` - Physical value cache [num_blocks, block_size, num_kv_heads * head_dim]
/// * `block_tables` - Block table for each request
/// * `seq_lens` - Sequence length for each request
/// * `config` - Configuration
pub fn batched_paged_attention(
    queries: ArrayView3<f32>,
    key_cache: ArrayView3<f32>,
    value_cache: ArrayView3<f32>,
    block_tables: &[BlockTable],
    seq_lens: &[usize],
    config: &PagedAttentionConfig,
) -> Array3<f32> {
    paged_attention_forward(
        queries,
        key_cache,
        value_cache,
        block_tables,
        seq_lens,
        config,
    )
}

/// Append new KV pairs to the paged cache
///
/// # Arguments
///
/// * `key` - New key tensor [num_tokens, num_kv_heads, head_dim]
/// * `value` - New value tensor [num_tokens, num_kv_heads, head_dim]
/// * `key_cache` - Physical key cache to update
/// * `value_cache` - Physical value cache to update
/// * `block_table` - Block table for this request
/// * `start_pos` - Starting position in sequence
/// * `config` - Configuration
pub fn append_kv_to_paged_cache(
    key: ArrayView3<f32>,
    value: ArrayView3<f32>,
    mut key_cache: ArrayViewMut3<f32>,
    mut value_cache: ArrayViewMut3<f32>,
    block_table: &BlockTable,
    start_pos: usize,
    config: &PagedAttentionConfig,
) {
    let num_tokens = key.shape()[0];
    let num_kv_heads = config.num_kv_heads;
    let head_dim = config.head_dim;
    let block_size = config.block_size;

    for token_idx in 0..num_tokens {
        let seq_pos = start_pos + token_idx;
        let block_idx = seq_pos / block_size;
        let block_offset = seq_pos % block_size;

        if block_idx >= block_table.len() {
            break;
        }

        let physical_block = block_table[block_idx];

        // Copy key and value to cache
        for kv_head in 0..num_kv_heads {
            for d in 0..head_dim {
                let cache_idx = kv_head * head_dim + d;
                key_cache[[physical_block, block_offset, cache_idx]] = key[[token_idx, kv_head, d]];
                value_cache[[physical_block, block_offset, cache_idx]] =
                    value[[token_idx, kv_head, d]];
            }
        }
    }
}

/// Copy blocks for copy-on-write (used in beam search)
pub fn copy_blocks(
    src_blocks: &[BlockId],
    dst_blocks: &[BlockId],
    mut key_cache: ArrayViewMut3<f32>,
    mut value_cache: ArrayViewMut3<f32>,
) {
    for (&src, &dst) in src_blocks.iter().zip(dst_blocks.iter()) {
        // Copy key block
        let src_key = key_cache.slice(s![src, .., ..]).to_owned();
        key_cache.slice_mut(s![dst, .., ..]).assign(&src_key);

        // Copy value block
        let src_value = value_cache.slice(s![src, .., ..]).to_owned();
        value_cache.slice_mut(s![dst, .., ..]).assign(&src_value);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use approx::assert_relative_eq;

    fn create_test_config() -> PagedAttentionConfig {
        PagedAttentionConfig::new(
            8,  // num_heads
            8,  // num_kv_heads (MHA)
            64, // head_dim
            16, // block_size
        )
    }

    #[test]
    fn test_paged_attention_single_request() {
        let config = create_test_config();
        let head_dim = config.head_dim;
        let num_heads = config.num_heads;
        let num_kv_heads = config.num_kv_heads;
        let block_size = config.block_size;

        // Single request with 2 blocks (32 tokens max)
        let seq_len = 20;
        let num_blocks = (seq_len + block_size - 1) / block_size;

        // Allocate caches
        let mut key_cache = Array3::zeros((num_blocks, block_size, num_kv_heads * head_dim));
        let mut value_cache = Array3::zeros((num_blocks, block_size, num_kv_heads * head_dim));

        // Fill cache with test data
        for block in 0..num_blocks {
            for offset in 0..block_size {
                let token_idx = block * block_size + offset;
                if token_idx < seq_len {
                    for kv_head in 0..num_kv_heads {
                        for d in 0..head_dim {
                            let idx = kv_head * head_dim + d;
                            key_cache[[block, offset, idx]] = ((token_idx + d) % 10) as f32 / 10.0;
                            value_cache[[block, offset, idx]] =
                                ((token_idx + d + 5) % 10) as f32 / 10.0;
                        }
                    }
                }
            }
        }

        // Query for single position
        let query =
            Array3::from_shape_fn((1, num_heads, head_dim), |(_, _, d)| (d % 10) as f32 / 10.0);

        let block_tables = vec![vec![0, 1]];
        let seq_lens = vec![seq_len];

        let output = paged_attention_forward(
            query.view(),
            key_cache.view(),
            value_cache.view(),
            &block_tables,
            &seq_lens,
            &config,
        );

        assert_eq!(output.shape(), &[1, num_heads, head_dim]);

        // Verify output is not all zeros
        let sum: f32 = output.iter().sum();
        assert!(sum.abs() > 1e-6, "Output should not be all zeros");
    }

    #[test]
    fn test_paged_attention_batched() {
        let config = create_test_config();
        let head_dim = config.head_dim;
        let num_heads = config.num_heads;
        let num_kv_heads = config.num_kv_heads;
        let block_size = config.block_size;

        // 3 requests with different sequence lengths
        let seq_lens = vec![10, 20, 15];
        let max_blocks = 3; // Enough for longest sequence

        // Allocate caches
        let mut key_cache = Array3::zeros((max_blocks * 3, block_size, num_kv_heads * head_dim));
        let mut value_cache = Array3::zeros((max_blocks * 3, block_size, num_kv_heads * head_dim));

        // Fill caches for each request
        for req in 0..3 {
            let base_block = req * max_blocks;
            for block in 0..max_blocks {
                for offset in 0..block_size {
                    for kv_head in 0..num_kv_heads {
                        for d in 0..head_dim {
                            let idx = kv_head * head_dim + d;
                            key_cache[[base_block + block, offset, idx]] = (req as f32 + 1.0) * 0.1;
                            value_cache[[base_block + block, offset, idx]] =
                                (req as f32 + 1.0) * 0.2;
                        }
                    }
                }
            }
        }

        // Queries for all requests
        let query = Array3::from_shape_fn((3, num_heads, head_dim), |(req, _, _)| {
            (req as f32 + 1.0) * 0.1
        });

        // Block tables: each request gets its own blocks
        let block_tables = vec![
            vec![0, 1], // Request 0: blocks 0-1
            vec![3, 4], // Request 1: blocks 3-4
            vec![6, 7], // Request 2: blocks 6-7
        ];

        let output = paged_attention_forward(
            query.view(),
            key_cache.view(),
            value_cache.view(),
            &block_tables,
            &seq_lens,
            &config,
        );

        assert_eq!(output.shape(), &[3, num_heads, head_dim]);

        // Each request should have different output due to different input scales
        let out0: f32 = output.slice(s![0, .., ..]).iter().sum();
        let out1: f32 = output.slice(s![1, .., ..]).iter().sum();
        let out2: f32 = output.slice(s![2, .., ..]).iter().sum();

        // Outputs should be proportional to value scale (0.2, 0.4, 0.6)
        assert!(out1 > out0);
        assert!(out2 > out1);
    }

    #[test]
    fn test_append_kv_to_cache() {
        let config = create_test_config();
        let head_dim = config.head_dim;
        let num_kv_heads = config.num_kv_heads;
        let block_size = config.block_size;

        // Allocate cache for 2 blocks
        let mut key_cache = Array3::zeros((2, block_size, num_kv_heads * head_dim));
        let mut value_cache = Array3::zeros((2, block_size, num_kv_heads * head_dim));

        // Create KV pairs for 5 tokens
        let num_tokens = 5;
        let key = Array3::from_shape_fn((num_tokens, num_kv_heads, head_dim), |(t, h, d)| {
            (t * 100 + h * 10 + d) as f32
        });
        let value = Array3::from_shape_fn((num_tokens, num_kv_heads, head_dim), |(t, h, d)| {
            (t * 100 + h * 10 + d) as f32 + 0.5
        });

        let block_table = vec![0, 1];

        append_kv_to_paged_cache(
            key.view(),
            value.view(),
            key_cache.view_mut(),
            value_cache.view_mut(),
            &block_table,
            0,
            &config,
        );

        // Verify data was written correctly
        for t in 0..num_tokens {
            let block_idx = t / block_size;
            let block_offset = t % block_size;

            for h in 0..num_kv_heads {
                for d in 0..head_dim {
                    let expected_key = (t * 100 + h * 10 + d) as f32;
                    let expected_value = (t * 100 + h * 10 + d) as f32 + 0.5;
                    let cache_idx = h * head_dim + d;

                    assert_relative_eq!(
                        key_cache[[block_idx, block_offset, cache_idx]],
                        expected_key,
                        epsilon = 1e-6
                    );
                    assert_relative_eq!(
                        value_cache[[block_idx, block_offset, cache_idx]],
                        expected_value,
                        epsilon = 1e-6
                    );
                }
            }
        }
    }

    #[test]
    fn test_gqa_paged_attention() {
        // Test with GQA (num_heads > num_kv_heads)
        let config = PagedAttentionConfig::new(
            8,  // num_heads
            2,  // num_kv_heads (GQA: 4 heads per KV head)
            64, // head_dim
            16, // block_size
        );

        let head_dim = config.head_dim;
        let num_heads = config.num_heads;
        let num_kv_heads = config.num_kv_heads;
        let block_size = config.block_size;

        let seq_len = 10;

        // Allocate caches
        let mut key_cache = Array3::zeros((1, block_size, num_kv_heads * head_dim));
        let mut value_cache = Array3::zeros((1, block_size, num_kv_heads * head_dim));

        // Fill cache
        for offset in 0..seq_len {
            for kv_head in 0..num_kv_heads {
                for d in 0..head_dim {
                    let idx = kv_head * head_dim + d;
                    key_cache[[0, offset, idx]] = 0.1;
                    value_cache[[0, offset, idx]] = 0.2;
                }
            }
        }

        let query = Array3::from_elem((1, num_heads, head_dim), 0.1);
        let block_tables = vec![vec![0]];
        let seq_lens = vec![seq_len];

        let output = paged_attention_forward(
            query.view(),
            key_cache.view(),
            value_cache.view(),
            &block_tables,
            &seq_lens,
            &config,
        );

        assert_eq!(output.shape(), &[1, num_heads, head_dim]);

        // All heads should produce the same output since they share KV
        let head0: Vec<f32> = output.slice(s![0, 0, ..]).iter().cloned().collect();
        let head4: Vec<f32> = output.slice(s![0, 4, ..]).iter().cloned().collect();

        // Heads 0 and 4 share KV head 0
        for d in 0..head_dim {
            assert_relative_eq!(head0[d], head4[d], epsilon = 1e-5);
        }
    }

    #[test]
    fn test_copy_blocks() {
        let config = create_test_config();
        let head_dim = config.head_dim;
        let num_kv_heads = config.num_kv_heads;
        let block_size = config.block_size;

        // Allocate cache with 4 blocks
        let mut key_cache = Array3::zeros((4, block_size, num_kv_heads * head_dim));
        let mut value_cache = Array3::zeros((4, block_size, num_kv_heads * head_dim));

        // Fill source blocks (0, 1) with data
        for block in 0..2 {
            for offset in 0..block_size {
                for idx in 0..(num_kv_heads * head_dim) {
                    key_cache[[block, offset, idx]] = (block * 1000 + offset * 10 + idx) as f32;
                    value_cache[[block, offset, idx]] =
                        (block * 1000 + offset * 10 + idx) as f32 + 0.5;
                }
            }
        }

        // Copy blocks 0,1 to 2,3
        copy_blocks(
            &[0, 1],
            &[2, 3],
            key_cache.view_mut(),
            value_cache.view_mut(),
        );

        // Verify copies
        for offset in 0..block_size {
            for idx in 0..(num_kv_heads * head_dim) {
                assert_relative_eq!(
                    key_cache[[0, offset, idx]],
                    key_cache[[2, offset, idx]],
                    epsilon = 1e-6
                );
                assert_relative_eq!(
                    key_cache[[1, offset, idx]],
                    key_cache[[3, offset, idx]],
                    epsilon = 1e-6
                );
            }
        }
    }
}
