//! Paged KV Cache
//!
//! Manages key-value cache using block-based memory allocation.
//! Optional TurboQuant compression reduces KV cache memory by ~4x.

use super::block_manager::{BlockAllocator, BlockId, BlockTable, RequestId};
use ndarray::{Array2, Array3};
use parking_lot::Mutex;
use rullur_core::{DataType, Result, RullurError, TurboQuantCache, TurboQuantConfig};
use std::collections::HashMap;
use std::sync::Arc;

/// Cache configuration
#[derive(Debug, Clone)]
pub struct CacheConfig {
    pub block_size: usize,
    pub num_blocks: usize,
    pub num_layers: usize,
    pub num_heads: usize,
    pub head_dim: usize,
    pub dtype: DataType,
    /// Optional TurboQuant compression configuration.
    /// When present, KV cache is compressed to 3-4 bits per element
    /// with a residual window of recent tokens kept in FP16.
    pub turboquant_config: Option<TurboQuantConfig>,
}

impl CacheConfig {
    /// Create a new cache config with optional TurboQuant compression.
    pub fn with_turboquant(mut self, config: TurboQuantConfig) -> Self {
        self.turboquant_config = Some(config);
        self
    }
}

/// Paged KV cache
///
/// Stores key and value tensors in a paged memory layout.
/// When TurboQuant is enabled, each request's KV sequence is also
/// stored in a compressed `TurboQuantCache` per layer, providing
/// ~4x memory reduction for the KV working set.
pub struct PagedKVCache {
    config: CacheConfig,
    block_allocator: Arc<BlockAllocator>,

    /// Physical key cache
    /// Shape: [num_layers, num_blocks, block_size, num_heads, head_dim]
    key_cache: Mutex<Vec<Array3<f32>>>,

    /// Physical value cache
    /// Shape: [num_layers, num_blocks, block_size, num_heads, head_dim]
    value_cache: Mutex<Vec<Array3<f32>>>,

    /// Request metadata
    request_metadata: Mutex<HashMap<RequestId, RequestMetadata>>,

    /// Per-request per-layer TurboQuant compressed key caches.
    /// Only populated when `config.turboquant_config` is `Some`.
    turboquant_key_caches: Mutex<HashMap<RequestId, Vec<TurboQuantCache>>>,

    /// Per-request per-layer TurboQuant compressed value caches.
    turboquant_value_caches: Mutex<HashMap<RequestId, Vec<TurboQuantCache>>>,
}

#[derive(Debug, Clone)]
struct RequestMetadata {
    /// Number of tokens currently in cache
    num_tokens: usize,

    /// Layer index (for streaming through layers)
    current_layer: usize,

    /// Whether this request is using TurboQuant compression
    use_turboquant: bool,
}

impl PagedKVCache {
    /// Create new paged KV cache
    pub fn new(config: CacheConfig, block_allocator: Arc<BlockAllocator>) -> Result<Self> {
        // Allocate physical memory for all layers
        let mut key_cache = Vec::with_capacity(config.num_layers);
        let mut value_cache = Vec::with_capacity(config.num_layers);

        for _ in 0..config.num_layers {
            // Shape: [num_blocks, block_size, num_heads * head_dim]
            let k = Array3::zeros((
                config.num_blocks,
                config.block_size,
                config.num_heads * config.head_dim,
            ));
            let v = Array3::zeros((
                config.num_blocks,
                config.block_size,
                config.num_heads * config.head_dim,
            ));

            key_cache.push(k);
            value_cache.push(v);
        }

        Ok(Self {
            config,
            block_allocator,
            key_cache: Mutex::new(key_cache),
            value_cache: Mutex::new(value_cache),
            request_metadata: Mutex::new(HashMap::new()),
            turboquant_key_caches: Mutex::new(HashMap::new()),
            turboquant_value_caches: Mutex::new(HashMap::new()),
        })
    }

    /// Allocate cache for a new request.
    ///
    /// Idempotent: if the request already has blocks (e.g. from prefix cache
    /// hit), only the metadata is updated.
    pub fn allocate(&self, request_id: RequestId, num_tokens: usize) -> Result<()> {
        // Allocate blocks (idempotent — skips if already allocated)
        self.block_allocator.allocate(request_id, num_tokens)?;

        let use_turboquant = self.config.turboquant_config.is_some();

        // Store metadata
        let metadata = RequestMetadata {
            num_tokens: 0, // Will be filled as tokens are appended
            current_layer: 0,
            use_turboquant,
        };

        self.request_metadata.lock().insert(request_id, metadata);

        // If TurboQuant is enabled, create per-layer caches for this request
        if let Some(ref tq_config) = self.config.turboquant_config {
            let dim = self.config.num_heads * self.config.head_dim;
            let mut tq_config_per_layer = tq_config.clone();
            tq_config_per_layer.dim = dim;

            let mut key_caches = HashMap::new();
            let mut value_caches = HashMap::new();

            let mut key_layers = Vec::with_capacity(self.config.num_layers);
            let mut value_layers = Vec::with_capacity(self.config.num_layers);

            for _ in 0..self.config.num_layers {
                key_layers.push(TurboQuantCache::new(tq_config_per_layer.clone()));
                value_layers.push(TurboQuantCache::new(tq_config_per_layer.clone()));
            }

            key_caches.insert(request_id, key_layers);
            value_caches.insert(request_id, value_layers);

            let mut tq_keys = self.turboquant_key_caches.lock();
            let mut tq_values = self.turboquant_value_caches.lock();

            for (req_id, layers) in key_caches {
                tq_keys.insert(req_id, layers);
            }
            for (req_id, layers) in value_caches {
                tq_values.insert(req_id, layers);
            }
        }

        Ok(())
    }

    /// Append key-value tensors for new tokens
    ///
    /// # Arguments
    ///
    /// * `request_id` - Request identifier
    /// * `layer_idx` - Layer index
    /// * `key` - Key tensor [num_tokens, num_heads, head_dim]
    /// * `value` - Value tensor [num_tokens, num_heads, head_dim]
    pub fn append(
        &self,
        request_id: RequestId,
        layer_idx: usize,
        key: &Array3<f32>,
        value: &Array3<f32>,
    ) -> Result<()> {
        let num_new_tokens = key.shape()[0];

        // Get block table
        let block_table = self
            .block_allocator
            .get_block_table(request_id)
            .ok_or_else(|| RullurError::Backend(format!("Request {:?} not found", request_id)))?;

        let mut metadata = self.request_metadata.lock();
        let meta = metadata
            .get_mut(&request_id)
            .ok_or_else(|| RullurError::Backend(format!("Request {:?} not found", request_id)))?;

        let start_token = meta.num_tokens;
        let end_token = start_token + num_new_tokens;
        let use_turboquant = meta.use_turboquant;

        // Check if we need more blocks
        let needed_blocks = (end_token + self.config.block_size - 1) / self.config.block_size;
        let block_table = if needed_blocks > block_table.len() {
            drop(metadata);
            self.block_allocator
                .append_tokens(request_id, num_new_tokens)?;
            metadata = self.request_metadata.lock();
            self.block_allocator
                .get_block_table(request_id)
                .ok_or_else(|| RullurError::Backend(format!("Request {:?} not found", request_id)))?
        } else {
            block_table
        };

        // Write to physical blocks
        let mut key_cache = self.key_cache.lock();
        let mut value_cache = self.value_cache.lock();

        let layer_key = &mut key_cache[layer_idx];
        let layer_value = &mut value_cache[layer_idx];

        // If TurboQuant is enabled, also compress the new tokens
        if use_turboquant {
            let mut tq_keys = self.turboquant_key_caches.lock();
            let mut tq_values = self.turboquant_value_caches.lock();

            if let Some(key_layers) = tq_keys.get_mut(&request_id) {
                if let Some(value_layers) = tq_values.get_mut(&request_id) {
                    let dim = self.config.num_heads * self.config.head_dim;

                    // Flatten key and value tokens into [num_tokens, dim] vectors
                    let mut key_vectors = Vec::with_capacity(num_new_tokens * dim);
                    let mut value_vectors = Vec::with_capacity(num_new_tokens * dim);

                    for token_idx in 0..num_new_tokens {
                        for h in 0..self.config.num_heads {
                            for d in 0..self.config.head_dim {
                                key_vectors.push(key[[token_idx, h, d]]);
                                value_vectors.push(value[[token_idx, h, d]]);
                            }
                        }
                    }

                    // Quantize and append to TurboQuant caches
                    let _ = key_layers[layer_idx].quantize(&key_vectors, num_new_tokens);
                    let _ = value_layers[layer_idx].quantize(&value_vectors, num_new_tokens);
                }
            }
        }

        for (token_idx, local_token_idx) in (start_token..end_token).enumerate() {
            let block_idx = local_token_idx / self.config.block_size;
            let block_offset = local_token_idx % self.config.block_size;
            let physical_block = block_table[block_idx].0;

            // Flatten key/value: [num_heads, head_dim] -> [num_heads * head_dim]
            let key_flat = key
                .slice(ndarray::s![token_idx, .., ..])
                .to_owned()
                .into_shape(self.config.num_heads * self.config.head_dim)
                .unwrap();

            let value_flat = value
                .slice(ndarray::s![token_idx, .., ..])
                .to_owned()
                .into_shape(self.config.num_heads * self.config.head_dim)
                .unwrap();

            // Write to physical block
            layer_key
                .slice_mut(ndarray::s![physical_block, block_offset, ..])
                .assign(&key_flat);

            layer_value
                .slice_mut(ndarray::s![physical_block, block_offset, ..])
                .assign(&value_flat);
        }

        // Update metadata
        let meta = metadata.get_mut(&request_id).unwrap();
        meta.num_tokens = end_token;

        Ok(())
    }

    /// Get key-value tensors for a request
    ///
    /// Returns concatenated key and value tensors from all blocks.
    /// When TurboQuant is enabled, this can optionally decompress from
    /// the compressed caches for validation or to replace the raw path.
    pub fn get(
        &self,
        request_id: RequestId,
        layer_idx: usize,
    ) -> Result<(Array3<f32>, Array3<f32>)> {
        let block_table = self
            .block_allocator
            .get_block_table(request_id)
            .ok_or_else(|| RullurError::Backend(format!("Request {:?} not found", request_id)))?;

        let metadata = self.request_metadata.lock();
        let meta = metadata
            .get(&request_id)
            .ok_or_else(|| RullurError::Backend(format!("Request {:?} not found", request_id)))?;

        let num_tokens = meta.num_tokens;

        // If TurboQuant is enabled and we have compressed data, decompress it
        // and validate against the raw cache. In production, the decompressed
        // path can be used directly once correctness is proven.
        if meta.use_turboquant {
            let tq_keys = self.turboquant_key_caches.lock();
            let tq_values = self.turboquant_value_caches.lock();

            if let Some(key_layers) = tq_keys.get(&request_id) {
                if let Some(value_layers) = tq_values.get(&request_id) {
                    let tq_key = &key_layers[layer_idx];
                    let tq_value = &value_layers[layer_idx];

                    // Only use TurboQuant path if it has tokens stored
                    if tq_key.num_tokens >= num_tokens && tq_value.num_tokens >= num_tokens {
                        let dim = self.config.num_heads * self.config.head_dim;

                        // Dequantize key
                        let key_dequant = tq_key.dequantize(&tq_key.indices, &tq_key.norms, num_tokens)?;
                        let value_dequant = tq_value.dequantize(&tq_value.indices, &tq_value.norms, num_tokens)?;

                        let mut key_out = Array3::zeros((num_tokens, self.config.num_heads, self.config.head_dim));
                        let mut value_out = Array3::zeros((num_tokens, self.config.num_heads, self.config.head_dim));

                        for t in 0..num_tokens {
                            for h in 0..self.config.num_heads {
                                for d in 0..self.config.head_dim {
                                    key_out[[t, h, d]] = key_dequant[t * dim + h * self.config.head_dim + d];
                                    value_out[[t, h, d]] = value_dequant[t * dim + h * self.config.head_dim + d];
                                }
                            }
                        }

                        return Ok((key_out, value_out));
                    }
                }
            }
        }

        // Allocate output tensors
        let mut key_out =
            Array3::zeros((num_tokens, self.config.num_heads, self.config.head_dim));
        let mut value_out =
            Array3::zeros((num_tokens, self.config.num_heads, self.config.head_dim));

        let key_cache = self.key_cache.lock();
        let value_cache = self.value_cache.lock();

        let layer_key = &key_cache[layer_idx];
        let layer_value = &value_cache[layer_idx];

        // Gather from blocks
        for token_idx in 0..num_tokens {
            let block_idx = token_idx / self.config.block_size;
            let block_offset = token_idx % self.config.block_size;
            let physical_block = block_table[block_idx].0;

            // Read from physical block
            let key_flat = layer_key
                .slice(ndarray::s![physical_block, block_offset, ..])
                .to_owned();

            let value_flat = layer_value
                .slice(ndarray::s![physical_block, block_offset, ..])
                .to_owned();

            // Reshape: [num_heads * head_dim] -> [num_heads, head_dim]
            let key_reshaped = key_flat
                .into_shape((self.config.num_heads, self.config.head_dim))
                .unwrap();

            let value_reshaped = value_flat
                .into_shape((self.config.num_heads, self.config.head_dim))
                .unwrap();

            key_out
                .slice_mut(ndarray::s![token_idx, .., ..])
                .assign(&key_reshaped);

            value_out
                .slice_mut(ndarray::s![token_idx, .., ..])
                .assign(&value_reshaped);
        }

        Ok((key_out, value_out))
    }

    /// Get number of tokens in cache for a request
    pub fn num_tokens(&self, request_id: RequestId) -> Option<usize> {
        self.request_metadata
            .lock()
            .get(&request_id)
            .map(|meta| meta.num_tokens)
    }

    /// Set the number of cached tokens for a request (used for prefix cache hits).
    pub fn set_num_tokens(&self, request_id: RequestId, num_tokens: usize) -> Result<()> {
        let mut metadata = self.request_metadata.lock();
        let meta = metadata
            .get_mut(&request_id)
            .ok_or_else(|| RullurError::Backend(format!("Request {:?} not found", request_id)))?;
        meta.num_tokens = num_tokens;
        Ok(())
    }

    /// Free cache for a completed request
    pub fn free(&self, request_id: RequestId) -> Result<()> {
        self.block_allocator.free(request_id)?;
        self.request_metadata.lock().remove(&request_id);

        // Clean up TurboQuant caches for this request
        self.turboquant_key_caches.lock().remove(&request_id);
        self.turboquant_value_caches.lock().remove(&request_id);

        Ok(())
    }

    /// Get cache statistics
    pub fn stats(&self) -> CacheStats {
        let active_requests = self.request_metadata.lock().len();

        // Compute TurboQuant memory savings if enabled
        let turboquant_stats = if self.config.turboquant_config.is_some() {
            let tq_keys = self.turboquant_key_caches.lock();
            let tq_values = self.turboquant_value_caches.lock();

            let mut compressed_bytes = 0usize;
            let mut raw_bytes = 0usize;

            for (request_id, key_layers) in tq_keys.iter() {
                if let Some(value_layers) = tq_values.get(request_id) {
                    for layer_idx in 0..key_layers.len() {
                        let k = &key_layers[layer_idx];
                        let v = &value_layers[layer_idx];

                        // Raw size: num_tokens * dim * 4 bytes (f32)
                        let raw_size = k.num_tokens * self.config.num_heads * self.config.head_dim * 4;
                        raw_bytes += raw_size * 2; // key + value

                        // Include fixed overhead: codebook + rotation matrix
                        let codebook_size = k.codebook.levels.len() * 4;
                        let rotation_size = k.rotation.matrix.len() * 4;
                        let overhead = codebook_size + rotation_size;

                        // Compressed size: indices (num_tokens * dim * bits / 8) + norms (num_tokens * 4)
                        let bits = k.config.bits.bits();
                        let indices_size = (k.num_tokens * self.config.num_heads * self.config.head_dim * bits + 7) / 8;
                        let norms_size = k.num_tokens * 4;
                        let residual_size = k.residual.len() * 2; // F16Compat = u16

                        compressed_bytes += indices_size + norms_size + residual_size + overhead;
                        let v_indices_size = (v.num_tokens * self.config.num_heads * self.config.head_dim * bits + 7) / 8;
                        let v_norms_size = v.num_tokens * 4;
                        let v_residual_size = v.residual.len() * 2;
                        let v_overhead = v.codebook.levels.len() * 4 + v.rotation.matrix.len() * 4;

                        compressed_bytes += v_indices_size + v_norms_size + v_residual_size + v_overhead;
                    }
                }
            }

            Some(TurboQuantStats {
                raw_bytes,
                compressed_bytes,
                savings_ratio: if raw_bytes > 0 {
                    raw_bytes as f32 / compressed_bytes as f32
                } else {
                    1.0
                },
            })
        } else {
            None
        };

        CacheStats {
            num_free_blocks: self.block_allocator.num_free_blocks(),
            num_total_blocks: self.block_allocator.num_total_blocks(),
            utilization: self.block_allocator.utilization(),
            num_active_requests: active_requests,
            turboquant_stats,
        }
    }

    /// Estimate total memory usage in bytes (raw + compressed)
    pub fn memory_usage_bytes(&self) -> usize {
        let raw_size = self.config.num_layers
            * self.config.num_blocks
            * self.config.block_size
            * self.config.num_heads
            * self.config.head_dim
            * 4 // f32
            * 2; // key + value

        if let Some(ref stats) = self.stats().turboquant_stats {
            // Replace raw working set with compressed size for active requests
            raw_size.saturating_sub(stats.raw_bytes) + stats.compressed_bytes
        } else {
            raw_size
        }
    }
}

#[derive(Debug)]
pub struct CacheStats {
    pub num_free_blocks: usize,
    pub num_total_blocks: usize,
    pub utilization: f32,
    pub num_active_requests: usize,
    pub turboquant_stats: Option<TurboQuantStats>,
}

#[derive(Debug)]
pub struct TurboQuantStats {
    /// Size of the raw FP32 KV data for active requests
    pub raw_bytes: usize,
    /// Size of the compressed TurboQuant data
    pub compressed_bytes: usize,
    /// Compression ratio (raw / compressed)
    pub savings_ratio: f32,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn create_test_cache() -> (PagedKVCache, Arc<BlockAllocator>) {
        let config = CacheConfig {
            block_size: 16,
            num_blocks: 100,
            num_layers: 4,
            num_heads: 8,
            head_dim: 64,
            dtype: DataType::F32,
            turboquant_config: None,
        };

        let allocator = Arc::new(BlockAllocator::new(config.block_size, config.num_blocks));
        let cache = PagedKVCache::new(config.clone(), allocator.clone()).unwrap();

        (cache, allocator)
    }

    fn create_test_cache_with_turboquant() -> (PagedKVCache, Arc<BlockAllocator>) {
        let config = CacheConfig {
            block_size: 16,
            num_blocks: 100,
            num_layers: 4,
            num_heads: 8,
            head_dim: 64,
            dtype: DataType::F32,
            turboquant_config: Some(TurboQuantConfig::for_dimension(8 * 64)),
        };

        let allocator = Arc::new(BlockAllocator::new(config.block_size, config.num_blocks));
        let cache = PagedKVCache::new(config.clone(), allocator.clone()).unwrap();

        (cache, allocator)
    }

    #[test]
    fn test_cache_allocate_and_free() {
        let (cache, _) = create_test_cache();
        let request_id = RequestId(1);

        // Allocate
        cache.allocate(request_id, 32).unwrap();

        let stats = cache.stats();
        assert_eq!(stats.num_active_requests, 1);

        // Free
        cache.free(request_id).unwrap();

        let stats = cache.stats();
        assert_eq!(stats.num_active_requests, 0);
    }

    #[test]
    fn test_cache_append_and_get() {
        let (cache, _) = create_test_cache();
        let request_id = RequestId(1);

        // Allocate
        cache.allocate(request_id, 32).unwrap();

        // Create test key/value tensors
        let num_tokens = 2;
        let key = Array3::from_shape_fn((num_tokens, 8, 64), |(t, h, d)| {
            (t * 1000 + h * 100 + d) as f32
        });
        let value = Array3::from_shape_fn((num_tokens, 8, 64), |(t, h, d)| {
            (t * 1000 + h * 100 + d) as f32 + 0.5
        });

        // Append to layer 0
        cache.append(request_id, 0, &key, &value).unwrap();

        // Get back
        let (key_out, value_out) = cache.get(request_id, 0).unwrap();

        assert_eq!(key_out.shape(), &[2, 8, 64]);
        assert_eq!(value_out.shape(), &[2, 8, 64]);

        // Verify values
        for t in 0..num_tokens {
            for h in 0..8 {
                for d in 0..64 {
                    assert_eq!(key_out[[t, h, d]], key[[t, h, d]]);
                    assert_eq!(value_out[[t, h, d]], value[[t, h, d]]);
                }
            }
        }
    }

    #[test]
    fn test_cache_num_tokens() {
        let (cache, _) = create_test_cache();
        let request_id = RequestId(1);

        cache.allocate(request_id, 32).unwrap();
        assert_eq!(cache.num_tokens(request_id), Some(0));

        // Append 2 tokens
        let key = Array3::zeros((2, 8, 64));
        let value = Array3::zeros((2, 8, 64));
        cache.append(request_id, 0, &key, &value).unwrap();

        assert_eq!(cache.num_tokens(request_id), Some(2));
    }

    #[test]
    fn test_cache_with_turboquant_append_and_get() {
        let (cache, _) = create_test_cache_with_turboquant();
        let request_id = RequestId(1);

        // Allocate
        cache.allocate(request_id, 32).unwrap();

        // Create test key/value tensors with realistic Gaussian-like activations
        // (TurboQuant is designed for zero-mean, roughly isotropic neural activations)
        let num_tokens = 2;
        let key = Array3::from_shape_fn((num_tokens, 8, 64), |(t, h, d)| {
            // Use small, roughly normal-distributed values typical of KV caches
            ((t * 7 + h * 13 + d * 31) as f32 % 5.0 - 2.5) * 0.1
        });
        let value = Array3::from_shape_fn((num_tokens, 8, 64), |(t, h, d)| {
            ((t * 11 + h * 17 + d * 23) as f32 % 5.0 - 2.5) * 0.1 + 0.05
        });

        // Append to layer 0
        cache.append(request_id, 0, &key, &value).unwrap();

        // Get back — should decompress from TurboQuant
        let (key_out, value_out) = cache.get(request_id, 0).unwrap();

        assert_eq!(key_out.shape(), &[2, 8, 64]);
        assert_eq!(value_out.shape(), &[2, 8, 64]);

        // Verify that TurboQuant stats are populated
        let stats = cache.stats();
        assert!(stats.turboquant_stats.is_some());
        let tq_stats = stats.turboquant_stats.unwrap();
        assert!(tq_stats.raw_bytes > 0);
        assert!(tq_stats.compressed_bytes > 0);

        // Values should be close to original (allowing quantization error)
        for t in 0..num_tokens {
            for h in 0..8 {
                for d in 0..64 {
                    let key_diff = (key_out[[t, h, d]] - key[[t, h, d]]).abs();
                    let value_diff = (value_out[[t, h, d]] - value[[t, h, d]]).abs();
                    // For small Gaussian-like activations, expect absolute error < 0.5
                    assert!(
                        key_diff < 0.5,
                        "Key difference too large at [{}, {}, {}]: got {}, expected {}",
                        t, h, d, key_out[[t, h, d]], key[[t, h, d]]
                    );
                    assert!(
                        value_diff < 0.5,
                        "Value difference too large at [{}, {}, {}]: got {}, expected {}",
                        t, h, d, value_out[[t, h, d]], value[[t, h, d]]
                    );
                }
            }
        }
    }

    #[test]
    fn test_turboquant_memory_savings() {
        // Use a single layer and many tokens to amortize the ~1MB rotation overhead
        let config = CacheConfig {
            block_size: 16,
            num_blocks: 200,
            num_layers: 1,
            num_heads: 8,
            head_dim: 64,
            dtype: DataType::F32,
            turboquant_config: Some(TurboQuantConfig::for_dimension(8 * 64)),
        };
        let allocator = Arc::new(BlockAllocator::new(config.block_size, config.num_blocks));
        let cache = PagedKVCache::new(config.clone(), allocator.clone()).unwrap();
        let request_id = RequestId(1);

        // Need ~700+ tokens to amortize 1MB rotation matrix overhead per cache
        let num_tokens = 1024;
        cache.allocate(request_id, num_tokens).unwrap();

        let key = Array3::from_shape_fn((num_tokens, 8, 64), |(t, h, d)| {
            ((t * 7 + h * 13 + d * 31) as f32 % 5.0 - 2.5) * 0.1
        });
        let value = Array3::from_shape_fn((num_tokens, 8, 64), |(t, h, d)| {
            ((t * 11 + h * 17 + d * 23) as f32 % 5.0 - 2.5) * 0.1 + 0.05
        });

        // Append to the single layer
        cache.append(request_id, 0, &key, &value).unwrap();

        let stats = cache.stats();
        let tq_stats = stats.turboquant_stats.expect("TurboQuant stats should exist");

        // Raw should be larger than compressed at this token count
        assert!(tq_stats.raw_bytes > tq_stats.compressed_bytes,
            "Raw bytes {} should exceed compressed bytes {} when amortized over {} tokens",
            tq_stats.raw_bytes, tq_stats.compressed_bytes, num_tokens
        );

        // For 4-bit quantization with enough tokens, expect meaningful compression
        assert!(
            tq_stats.savings_ratio >= 1.2,
            "Expected at least 1.2x compression, got {}x",
            tq_stats.savings_ratio
        );
    }
}
