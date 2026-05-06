//! GPU-resident KV Cache for autoregressive serving
//!
//! Stores K and V tensors directly on the GPU so that decode steps can read
//! cached context without round-tripping to the host.
//!
//! Layout per layer:
//! ```text
//! key_cache[layer][batch][seq][kv_hidden]
//! value_cache[layer][batch][seq][kv_hidden]
//! ```
//! where kv_hidden = num_kv_heads * head_dim

use crate::{CudaBuffer, CudaError, CudaResult};

/// Per-layer GPU cache buffers.
#[cfg(feature = "cuda")]
pub struct CudaKVCacheLayer {
    /// Key cache: [batch, max_seq_len, kv_hidden]
    pub key_cache: CudaBuffer<f32>,
    /// Value cache: [batch, max_seq_len, kv_hidden]
    pub value_cache: CudaBuffer<f32>,
    /// Current sequence length per batch entry
    pub seq_lens: Vec<usize>,
    /// Maximum sequence length this layer was allocated for
    pub max_seq_len: usize,
}

/// GPU-resident KV Cache for all layers.
#[cfg(feature = "cuda")]
pub struct CudaKVCache {
    /// One entry per transformer layer
    pub layers: Vec<CudaKVCacheLayer>,
    /// Maximum sequence length
    pub max_seq_len: usize,
    /// Number of KV heads
    pub num_kv_heads: usize,
    /// Head dimension
    pub head_dim: usize,
    /// Batch size
    pub batch_size: usize,
    /// KV hidden dimension (num_kv_heads * head_dim)
    pub kv_hidden: usize,
}

#[cfg(feature = "cuda")]
impl CudaKVCache {
    /// Allocate a new KV cache on the GPU.
    pub fn new(
        num_layers: usize,
        batch_size: usize,
        max_seq_len: usize,
        num_kv_heads: usize,
        head_dim: usize,
    ) -> CudaResult<Self> {
        let kv_hidden = num_kv_heads * head_dim;
        let row_bytes = max_seq_len * kv_hidden * std::mem::size_of::<f32>();
        let layer_bytes = batch_size * row_bytes;

        let mut layers = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            let mut key_cache = CudaBuffer::<f32>::new(layer_bytes / std::mem::size_of::<f32>())?;
            let mut value_cache = CudaBuffer::<f32>::new(layer_bytes / std::mem::size_of::<f32>())?;

            // Zero-initialise
            let zeros = vec![0.0f32; layer_bytes / std::mem::size_of::<f32>()];
            key_cache.copy_from_host(&zeros)?;
            value_cache.copy_from_host(&zeros)?;

            layers.push(CudaKVCacheLayer {
                key_cache,
                value_cache,
                seq_lens: vec![0; batch_size],
                max_seq_len,
            });
        }

        Ok(Self {
            layers,
            max_seq_len,
            num_kv_heads,
            head_dim,
            batch_size,
            kv_hidden,
        })
    }

    /// Number of valid cached rows for a given layer (first batch entry).
    /// Backward-compatible alias for single-batch use.
    pub fn seq_len(&self, layer_idx: usize) -> usize {
        self.layers[layer_idx].seq_lens[0]
    }

    /// Number of valid cached rows for a given layer and batch entry
    pub fn seq_len_batch(&self, layer_idx: usize, batch_idx: usize) -> usize {
        self.layers[layer_idx].seq_lens[batch_idx]
    }

    /// Total sequence length across all batches for a layer
    pub fn total_seq_len(&self, layer_idx: usize) -> usize {
        self.layers[layer_idx].seq_lens.iter().sum()
    }

    /// Reset the cache for a new sequence
    pub fn clear(&mut self) {
        for layer in &mut self.layers {
            for s in &mut layer.seq_lens {
                *s = 0;
            }
        }
    }

    /// Reset a specific batch entry for a new sequence
    pub fn clear_batch(&mut self, batch_idx: usize) {
        for layer in &mut self.layers {
            layer.seq_lens[batch_idx] = 0;
        }
    }

    /// Append new K/V vectors to the cache for a specific layer and batch.
    ///
    /// # Arguments
    /// * `layer_idx` - Transformer layer index
    /// * `batch_idx` - Batch entry index
    /// * `k_ptr` - Device pointer to new K data [seq_len_new, kv_hidden]
    /// * `v_ptr` - Device pointer to new V data [seq_len_new, kv_hidden]
    /// * `seq_len_new` - Number of new tokens to append
    ///
    /// # Safety
    /// k_ptr and v_ptr must be valid device pointers.
    pub unsafe fn append(
        &mut self,
        layer_idx: usize,
        batch_idx: usize,
        k_ptr: *const f32,
        v_ptr: *const f32,
        seq_len_new: usize,
    ) -> CudaResult<()> {
        let layer = &mut self.layers[layer_idx];
        let current_len = layer.seq_lens[batch_idx];

        if current_len + seq_len_new > layer.max_seq_len {
            return Err(CudaError::InvalidArgument(format!(
                "KV cache overflow: layer={}, batch={}, current={}, new={}, max={}",
                layer_idx, batch_idx, current_len, seq_len_new, layer.max_seq_len
            )));
        }

        if seq_len_new == 0 {
            return Ok(());
        }

        let kv_hidden = self.kv_hidden;
        let bytes_to_copy = seq_len_new * kv_hidden * std::mem::size_of::<f32>();

        // Compute destination offsets
        let dst_offset = (batch_idx * layer.max_seq_len + current_len) * kv_hidden;

        // Copy K
        let k_dst = layer
            .key_cache
            .as_raw_ptr()
            .add(dst_offset * std::mem::size_of::<f32>()) as *mut f32;
        crate::ffi::cudaMemcpyAsync(
            k_dst as *mut std::ffi::c_void,
            k_ptr as *const std::ffi::c_void,
            bytes_to_copy,
            crate::ffi::CUDA_MEMCPY_DEVICE_TO_DEVICE,
            std::ptr::null_mut(), // default stream
        );

        // Copy V
        let v_dst = layer
            .value_cache
            .as_raw_ptr()
            .add(dst_offset * std::mem::size_of::<f32>()) as *mut f32;
        crate::ffi::cudaMemcpyAsync(
            v_dst as *mut std::ffi::c_void,
            v_ptr as *const std::ffi::c_void,
            bytes_to_copy,
            crate::ffi::CUDA_MEMCPY_DEVICE_TO_DEVICE,
            std::ptr::null_mut(),
        );

        layer.seq_lens[batch_idx] = current_len + seq_len_new;
        Ok(())
    }

    /// Get device pointers and sequence length for a layer and batch entry.
    ///
    /// Returns (k_ptr, v_ptr, seq_len) where the pointers point to the
    /// cached K/V data for the given batch entry.
    pub fn get_kv_ptrs(
        &self,
        layer_idx: usize,
        batch_idx: usize,
    ) -> CudaResult<(*const f32, *const f32, usize)> {
        let layer = &self.layers[layer_idx];
        let seq_len = layer.seq_lens[batch_idx];
        let kv_hidden = self.kv_hidden;

        let offset = (batch_idx * layer.max_seq_len) * kv_hidden;

        let k_ptr = unsafe {
            layer
                .key_cache
                .as_raw_ptr()
                .add(offset * std::mem::size_of::<f32>())
        } as *const f32;
        let v_ptr = unsafe {
            layer
                .value_cache
                .as_raw_ptr()
                .add(offset * std::mem::size_of::<f32>())
        } as *const f32;

        Ok((k_ptr, v_ptr, seq_len))
    }

    /// Total GPU memory consumed by the cache, in bytes.
    pub fn memory_bytes(&self) -> usize {
        let layer_bytes =
            self.batch_size * self.max_seq_len * self.kv_hidden * std::mem::size_of::<f32>();
        2 * self.layers.len() * layer_bytes // key + value
    }
}

// ---------------------------------------------------------------------------
// Non-CUDA stubs
// ---------------------------------------------------------------------------
#[cfg(not(feature = "cuda"))]
pub struct CudaKVCacheLayer;

#[cfg(not(feature = "cuda"))]
pub struct CudaKVCache;

#[cfg(not(feature = "cuda"))]
impl CudaKVCache {
    pub fn new(
        _num_layers: usize,
        _batch_size: usize,
        _max_seq_len: usize,
        _num_kv_heads: usize,
        _head_dim: usize,
    ) -> Result<Self, String> {
        Err("CudaKVCache requires the 'cuda' feature".to_string())
    }
}
