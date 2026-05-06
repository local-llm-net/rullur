//! KV cache for efficient autoregressive generation

use rullur_core::{Result, RullurError};
use std::collections::HashMap;

/// Key-Value cache for transformer attention
///
/// Stores cached K and V tensors for each layer to avoid recomputation
/// during autoregressive generation.
#[derive(Debug)]
pub struct KVCache {
    /// Cache for each layer: (key_cache, value_cache)
    /// key_cache: [batch, num_heads, cached_seq_len, head_dim]
    /// value_cache: [batch, num_heads, cached_seq_len, head_dim]
    layer_caches: HashMap<usize, LayerCache>,

    /// Current sequence length in cache
    cached_seq_len: usize,

    /// Maximum sequence length supported
    max_seq_len: usize,
}

/// Cache for a single transformer layer
#[derive(Debug, Clone)]
pub struct LayerCache {
    /// Cached key states
    pub key_cache: Vec<f32>,

    /// Cached value states
    pub value_cache: Vec<f32>,

    /// Shape: [batch, num_heads, seq_len, head_dim]
    pub batch_size: usize,
    pub num_heads: usize,
    pub seq_len: usize,
    pub head_dim: usize,
}

impl KVCache {
    /// Create a new KV cache
    pub fn new(max_seq_len: usize) -> Self {
        Self {
            layer_caches: HashMap::new(),
            cached_seq_len: 0,
            max_seq_len,
        }
    }

    /// Get the current cached sequence length
    pub fn len(&self) -> usize {
        self.cached_seq_len
    }

    /// Check if cache is empty
    pub fn is_empty(&self) -> bool {
        self.cached_seq_len == 0
    }

    /// Get cache for a specific layer
    pub fn get_layer_cache(&self, layer_idx: usize) -> Option<&LayerCache> {
        self.layer_caches.get(&layer_idx)
    }

    /// Update cache for a layer with new K and V
    #[allow(clippy::too_many_arguments)]
    pub fn update_layer(
        &mut self,
        layer_idx: usize,
        new_keys: &[f32],
        new_values: &[f32],
        batch_size: usize,
        num_heads: usize,
        new_seq_len: usize,
        head_dim: usize,
    ) -> Result<()> {
        // Check if we're exceeding max sequence length
        let total_seq_len = self.cached_seq_len + new_seq_len;
        if total_seq_len > self.max_seq_len {
            return Err(RullurError::Backend(format!(
                "Sequence length {} exceeds max {}",
                total_seq_len, self.max_seq_len
            )));
        }

        // Get or create layer cache
        let layer_cache = self
            .layer_caches
            .entry(layer_idx)
            .or_insert_with(|| LayerCache {
                key_cache: Vec::new(),
                value_cache: Vec::new(),
                batch_size,
                num_heads,
                seq_len: 0,
                head_dim,
            });

        // Append new keys and values
        layer_cache.key_cache.extend_from_slice(new_keys);
        layer_cache.value_cache.extend_from_slice(new_values);
        layer_cache.seq_len += new_seq_len;

        // Update global cached length (only once, not per layer)
        if layer_idx == 0 {
            self.cached_seq_len = total_seq_len;
        }

        Ok(())
    }

    /// Clear all caches
    pub fn clear(&mut self) {
        self.layer_caches.clear();
        self.cached_seq_len = 0;
    }

    /// Clear cache for a specific layer
    pub fn clear_layer(&mut self, layer_idx: usize) {
        self.layer_caches.remove(&layer_idx);
    }

    /// Get total memory usage in bytes
    pub fn memory_usage(&self) -> usize {
        self.layer_caches
            .values()
            .map(|cache| {
                (cache.key_cache.len() + cache.value_cache.len()) * std::mem::size_of::<f32>()
            })
            .sum()
    }
}

impl LayerCache {
    /// Get the total number of cached elements
    pub fn total_elements(&self) -> usize {
        self.batch_size * self.num_heads * self.seq_len * self.head_dim
    }

    /// Validate cache consistency
    pub fn validate(&self) -> Result<()> {
        let expected_size = self.total_elements();

        if self.key_cache.len() != expected_size {
            return Err(RullurError::Backend(format!(
                "Key cache size mismatch: expected {}, got {}",
                expected_size,
                self.key_cache.len()
            )));
        }

        if self.value_cache.len() != expected_size {
            return Err(RullurError::Backend(format!(
                "Value cache size mismatch: expected {}, got {}",
                expected_size,
                self.value_cache.len()
            )));
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_kv_cache_creation() {
        let cache = KVCache::new(2048);
        assert_eq!(cache.len(), 0);
        assert!(cache.is_empty());
        assert_eq!(cache.max_seq_len, 2048);
    }

    #[test]
    fn test_kv_cache_update() {
        let mut cache = KVCache::new(2048);

        let batch_size = 1;
        let num_heads = 4;
        let seq_len = 1;
        let head_dim = 64;

        let size = batch_size * num_heads * seq_len * head_dim;
        let keys = vec![1.0f32; size];
        let values = vec![2.0f32; size];

        cache
            .update_layer(0, &keys, &values, batch_size, num_heads, seq_len, head_dim)
            .unwrap();

        assert_eq!(cache.len(), 1);
        assert!(!cache.is_empty());

        let layer_cache = cache.get_layer_cache(0).unwrap();
        assert_eq!(layer_cache.seq_len, 1);
        assert_eq!(layer_cache.key_cache.len(), size);
        assert_eq!(layer_cache.value_cache.len(), size);
    }

    #[test]
    fn test_kv_cache_incremental_update() {
        let mut cache = KVCache::new(2048);

        let batch_size = 1;
        let num_heads = 4;
        let head_dim = 64;

        // Add first token
        let size = batch_size * num_heads * 1 * head_dim;
        let keys1 = vec![1.0f32; size];
        let values1 = vec![2.0f32; size];

        cache
            .update_layer(0, &keys1, &values1, batch_size, num_heads, 1, head_dim)
            .unwrap();

        assert_eq!(cache.len(), 1);

        // Add second token
        let keys2 = vec![3.0f32; size];
        let values2 = vec![4.0f32; size];

        cache
            .update_layer(0, &keys2, &values2, batch_size, num_heads, 1, head_dim)
            .unwrap();

        assert_eq!(cache.len(), 2);

        let layer_cache = cache.get_layer_cache(0).unwrap();
        assert_eq!(layer_cache.seq_len, 2);
        assert_eq!(layer_cache.key_cache.len(), size * 2);
    }

    #[test]
    fn test_kv_cache_clear() {
        let mut cache = KVCache::new(2048);

        let size = 256;
        let keys = vec![1.0f32; size];
        let values = vec![2.0f32; size];

        cache.update_layer(0, &keys, &values, 1, 4, 1, 64).unwrap();
        assert_eq!(cache.len(), 1);

        cache.clear();
        assert_eq!(cache.len(), 0);
        assert!(cache.is_empty());
    }

    #[test]
    fn test_kv_cache_max_seq_len() {
        let mut cache = KVCache::new(2); // Very small max

        let size = 256;
        let keys = vec![1.0f32; size];
        let values = vec![2.0f32; size];

        // First update should work
        cache.update_layer(0, &keys, &values, 1, 4, 1, 64).unwrap();

        // Second update should work
        cache.update_layer(0, &keys, &values, 1, 4, 1, 64).unwrap();

        // Third update should fail (exceeds max_seq_len)
        let result = cache.update_layer(0, &keys, &values, 1, 4, 1, 64);
        assert!(result.is_err());
    }

    #[test]
    fn test_layer_cache_validation() {
        let cache = LayerCache {
            key_cache: vec![1.0; 256],
            value_cache: vec![2.0; 256],
            batch_size: 1,
            num_heads: 4,
            seq_len: 1,
            head_dim: 64,
        };

        // Should be valid
        cache.validate().unwrap();

        // Create invalid cache
        let invalid_cache = LayerCache {
            key_cache: vec![1.0; 100], // Wrong size
            value_cache: vec![2.0; 256],
            batch_size: 1,
            num_heads: 4,
            seq_len: 1,
            head_dim: 64,
        };

        // Should fail validation
        assert!(invalid_cache.validate().is_err());
    }

    #[test]
    fn test_memory_usage() {
        let mut cache = KVCache::new(2048);

        let size = 256;
        let keys = vec![1.0f32; size];
        let values = vec![2.0f32; size];

        cache.update_layer(0, &keys, &values, 1, 4, 1, 64).unwrap();

        // Memory usage should be (keys + values) * sizeof(f32)
        let expected = (size + size) * std::mem::size_of::<f32>();
        assert_eq!(cache.memory_usage(), expected);
    }
}
