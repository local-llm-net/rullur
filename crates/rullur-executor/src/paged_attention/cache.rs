//! Paged KV Cache
//!
//! Manages key-value cache using block-based memory allocation.

use super::block_manager::{BlockAllocator, BlockId, BlockTable, RequestId};
use ndarray::{Array2, Array3};
use parking_lot::Mutex;
use rullur_core::{DataType, Result, RullurError};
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
}

/// Paged KV cache
///
/// Stores key and value tensors in a paged memory layout.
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
}

#[derive(Debug, Clone)]
struct RequestMetadata {
    /// Number of tokens currently in cache
    num_tokens: usize,

    /// Layer index (for streaming through layers)
    current_layer: usize,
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
        })
    }

    /// Allocate cache for a new request
    pub fn allocate(&self, request_id: RequestId, num_tokens: usize) -> Result<()> {
        // Allocate blocks
        self.block_allocator.allocate(request_id, num_tokens)?;

        // Store metadata
        let metadata = RequestMetadata {
            num_tokens: 0, // Will be filled as tokens are appended
            current_layer: 0,
        };

        self.request_metadata.lock().insert(request_id, metadata);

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

        // Check if we need more blocks
        let needed_blocks = (end_token + self.config.block_size - 1) / self.config.block_size;
        if needed_blocks > block_table.len() {
            drop(metadata);
            self.block_allocator
                .append_tokens(request_id, num_new_tokens)?;
            metadata = self.request_metadata.lock();
        }

        // Write to physical blocks
        let mut key_cache = self.key_cache.lock();
        let mut value_cache = self.value_cache.lock();

        let layer_key = &mut key_cache[layer_idx];
        let layer_value = &mut value_cache[layer_idx];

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

    /// Free cache for a completed request
    pub fn free(&self, request_id: RequestId) -> Result<()> {
        self.block_allocator.free(request_id)?;
        self.request_metadata.lock().remove(&request_id);
        Ok(())
    }

    /// Get cache statistics
    pub fn stats(&self) -> CacheStats {
        CacheStats {
            num_free_blocks: self.block_allocator.num_free_blocks(),
            num_total_blocks: self.block_allocator.num_total_blocks(),
            utilization: self.block_allocator.utilization(),
            num_active_requests: self.request_metadata.lock().len(),
        }
    }
}

#[derive(Debug)]
pub struct CacheStats {
    pub num_free_blocks: usize,
    pub num_total_blocks: usize,
    pub utilization: f32,
    pub num_active_requests: usize,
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
}
