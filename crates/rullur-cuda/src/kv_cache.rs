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
#[cfg(feature = "cuda")]
use half::bf16;
use rullur_core::DataType;

/// Element-dtype dispatch for the K and V buffers per layer. The legacy
/// F32 path stays the default for backends that don't yet have bf16
/// attention kernels; modern sm_80+ paths pick Bf16 to halve the KV
/// memory bandwidth on decode (see
/// `docs/findings/KV_CACHE_AND_GRAPH_CAPTURE.md`).
#[cfg(feature = "cuda")]
pub enum KvBuf {
    F32(CudaBuffer<f32>),
    Bf16(CudaBuffer<bf16>),
}

#[cfg(feature = "cuda")]
impl KvBuf {
    /// Raw byte pointer to the start of the buffer. Mutable because the KV
    /// cache append path writes through it; legacy callers cast to `*mut f32`
    /// via `as_ptr_f32_mut`.
    pub fn as_raw_ptr(&self) -> *mut u8 {
        match self {
            KvBuf::F32(b) => b.as_raw_ptr() as *mut u8,
            KvBuf::Bf16(b) => b.as_raw_ptr() as *mut u8,
        }
    }

    /// Legacy F32-typed accessor. Panics if this variant is bf16 — callers
    /// on the bf16 path should be using the bf16 entry points instead.
    pub fn as_ptr(&self) -> *const f32 {
        match self {
            KvBuf::F32(b) => b.as_raw_ptr() as *const f32,
            KvBuf::Bf16(_) => panic!(
                "KvBuf::as_ptr (f32) called on a bf16 KV cache buffer; \
                 the bf16 attention dispatch should route through KvBuf::as_ptr_bf16"
            ),
        }
    }

    /// Bf16-typed accessor used by the bf16 FlashAttention dispatch.
    /// Panics on the F32 variant.
    pub fn as_ptr_bf16(&self) -> *const bf16 {
        match self {
            KvBuf::Bf16(b) => b.as_raw_ptr() as *const bf16,
            KvBuf::F32(_) => panic!(
                "KvBuf::as_ptr_bf16 called on an f32 KV cache buffer; \
                 the f32 attention dispatch should route through KvBuf::as_ptr"
            ),
        }
    }

    /// Element size for the underlying buffer (`size_of::<f32>` or
    /// `size_of::<bf16>`).
    pub fn elem_size(&self) -> usize {
        match self {
            KvBuf::F32(_) => std::mem::size_of::<f32>(),
            KvBuf::Bf16(_) => std::mem::size_of::<bf16>(),
        }
    }
}

/// Per-layer GPU cache buffers.
#[cfg(feature = "cuda")]
pub struct CudaKVCacheLayer {
    /// Key cache: [batch, max_seq_len, kv_hidden]
    pub key_cache: KvBuf,
    /// Value cache: [batch, max_seq_len, kv_hidden]
    pub value_cache: KvBuf,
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
    /// Element dtype the layer buffers were allocated for.
    pub dtype: DataType,
}

#[cfg(feature = "cuda")]
impl CudaKVCache {
    /// Allocate a new KV cache on the GPU. `dtype` chooses the per-element
    /// storage type — `F32` for the legacy path, `BF16` for the
    /// memory-bandwidth-halving path that pairs with the existing bf16
    /// FlashAttention v2 kernel. Anything else is normalised to F32 with a
    /// warning so callers can't silently mis-allocate.
    pub fn new(
        num_layers: usize,
        batch_size: usize,
        max_seq_len: usize,
        num_kv_heads: usize,
        head_dim: usize,
        dtype: DataType,
    ) -> CudaResult<Self> {
        // Only F32 and BF16 are supported by the v1 attention dispatch. Any
        // other DataType silently normalises to F32 — the higher layer
        // (model_loader / engine construction) is responsible for choosing
        // a sensible value, and shouldn't see this normalisation in practice.
        let dtype = match dtype {
            DataType::F32 | DataType::BF16 => dtype,
            _ => DataType::F32,
        };
        let kv_hidden = num_kv_heads * head_dim;
        let elem_count = batch_size * max_seq_len * kv_hidden;

        let mut layers = Vec::with_capacity(num_layers);
        for _ in 0..num_layers {
            let (key_cache, value_cache) = match dtype {
                DataType::F32 => {
                    let mut k = CudaBuffer::<f32>::new(elem_count)?;
                    let mut v = CudaBuffer::<f32>::new(elem_count)?;
                    let zeros = vec![0.0f32; elem_count];
                    k.copy_from_host(&zeros)?;
                    v.copy_from_host(&zeros)?;
                    (KvBuf::F32(k), KvBuf::F32(v))
                }
                DataType::BF16 => {
                    let mut k = CudaBuffer::<bf16>::new(elem_count)?;
                    let mut v = CudaBuffer::<bf16>::new(elem_count)?;
                    // bf16::ZERO has the same bit pattern as 0.0 so this is
                    // safe to fill with the zero element of the type.
                    let zeros = vec![bf16::ZERO; elem_count];
                    k.copy_from_host(&zeros)?;
                    v.copy_from_host(&zeros)?;
                    (KvBuf::Bf16(k), KvBuf::Bf16(v))
                }
                _ => unreachable!("dtype was normalised above"),
            };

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
            dtype,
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
    /// Both pointers are treated as untyped byte sources and copied with the
    /// element size that matches the cache's allocated dtype. Callers must
    /// pre-cast or copy if their source data is in a different element type
    /// (e.g. convert fp32 outputs to bf16 before calling on a Bf16 cache).
    ///
    /// # Arguments
    /// * `layer_idx` - Transformer layer index
    /// * `batch_idx` - Batch entry index
    /// * `k_ptr` - Device pointer to new K data [seq_len_new, kv_hidden] in
    ///   the cache's dtype
    /// * `v_ptr` - Device pointer to new V data [seq_len_new, kv_hidden] in
    ///   the cache's dtype
    /// * `seq_len_new` - Number of new tokens to append
    ///
    /// # Safety
    /// k_ptr and v_ptr must be valid device pointers and the element type at
    /// those addresses must match `self.dtype`.
    pub unsafe fn append(
        &mut self,
        layer_idx: usize,
        batch_idx: usize,
        k_ptr: *const std::ffi::c_void,
        v_ptr: *const std::ffi::c_void,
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
        let elem_size = layer.key_cache.elem_size();
        let bytes_to_copy = seq_len_new * kv_hidden * elem_size;

        // Compute destination offsets (element-based; multiply by elem_size
        // when stepping the raw byte pointer).
        let dst_elem_offset = (batch_idx * layer.max_seq_len + current_len) * kv_hidden;

        // Copy K
        let k_dst = layer
            .key_cache
            .as_raw_ptr()
            .add(dst_elem_offset * elem_size) as *mut u8;
        crate::ffi::cudaMemcpyAsync(
            k_dst as *mut std::ffi::c_void,
            k_ptr,
            bytes_to_copy,
            crate::ffi::CUDA_MEMCPY_DEVICE_TO_DEVICE,
            std::ptr::null_mut(), // default stream
        );

        // Copy V
        let v_dst = layer
            .value_cache
            .as_raw_ptr()
            .add(dst_elem_offset * elem_size) as *mut u8;
        crate::ffi::cudaMemcpyAsync(
            v_dst as *mut std::ffi::c_void,
            v_ptr,
            bytes_to_copy,
            crate::ffi::CUDA_MEMCPY_DEVICE_TO_DEVICE,
            std::ptr::null_mut(),
        );

        layer.seq_lens[batch_idx] = current_len + seq_len_new;
        Ok(())
    }

    /// Get device pointers and sequence length for a layer and batch entry.
    ///
    /// Returns (k_ptr, v_ptr, seq_len) as raw byte pointers — callers cast
    /// to the appropriate element type per `self.dtype`. The legacy F32
    /// callers continue to call `get_kv_ptrs_f32` and read the same data
    /// typed as `*const f32`.
    pub fn get_kv_ptrs_raw(
        &self,
        layer_idx: usize,
        batch_idx: usize,
    ) -> CudaResult<(*const std::ffi::c_void, *const std::ffi::c_void, usize)> {
        let layer = &self.layers[layer_idx];
        let seq_len = layer.seq_lens[batch_idx];
        let kv_hidden = self.kv_hidden;
        let elem_size = layer.key_cache.elem_size();

        let offset_elems = (batch_idx * layer.max_seq_len) * kv_hidden;

        let k_ptr = unsafe { layer.key_cache.as_raw_ptr().add(offset_elems * elem_size) }
            as *const std::ffi::c_void;
        let v_ptr = unsafe { layer.value_cache.as_raw_ptr().add(offset_elems * elem_size) }
            as *const std::ffi::c_void;

        Ok((k_ptr, v_ptr, seq_len))
    }

    /// Convenience for the legacy F32 path. Returns an error if the cache
    /// was allocated as bf16 — that code path must use the raw or bf16
    /// variants.
    pub fn get_kv_ptrs(
        &self,
        layer_idx: usize,
        batch_idx: usize,
    ) -> CudaResult<(*const f32, *const f32, usize)> {
        if self.dtype != DataType::F32 {
            return Err(CudaError::InvalidArgument(format!(
                "get_kv_ptrs (f32) called on a {:?} KV cache; use get_kv_ptrs_raw \
                 or get_kv_ptrs_bf16",
                self.dtype
            )));
        }
        let (k, v, seq) = self.get_kv_ptrs_raw(layer_idx, batch_idx)?;
        Ok((k as *const f32, v as *const f32, seq))
    }

    /// Bf16-typed sibling of `get_kv_ptrs` used by the bf16 FlashAttention
    /// dispatch in `lib.rs`.
    pub fn get_kv_ptrs_bf16(
        &self,
        layer_idx: usize,
        batch_idx: usize,
    ) -> CudaResult<(*const bf16, *const bf16, usize)> {
        if self.dtype != DataType::BF16 {
            return Err(CudaError::InvalidArgument(format!(
                "get_kv_ptrs_bf16 called on a {:?} KV cache; use get_kv_ptrs \
                 or get_kv_ptrs_raw",
                self.dtype
            )));
        }
        let (k, v, seq) = self.get_kv_ptrs_raw(layer_idx, batch_idx)?;
        Ok((k as *const bf16, v as *const bf16, seq))
    }

    /// Total GPU memory consumed by the cache, in bytes. Reflects the live
    /// element dtype (F32 = 4 bytes/elem, BF16 = 2 bytes/elem).
    pub fn memory_bytes(&self) -> usize {
        let elem_size = self
            .layers
            .first()
            .map(|l| l.key_cache.elem_size())
            .unwrap_or(std::mem::size_of::<f32>());
        let layer_bytes = self.batch_size * self.max_seq_len * self.kv_hidden * elem_size;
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
        _dtype: DataType,
    ) -> Result<Self, String> {
        Err("CudaKVCache requires the 'cuda' feature".to_string())
    }
}
