//! Rotary Position Embedding (RoPE) wrapper

use crate::ffi::{
    launch_rope_fp16, launch_rope_fp32, precompute_rope_cache_bf16_launch,
    precompute_rope_cache_fp16_launch, precompute_rope_cache_fp32_launch, CudaStreamT,
};
use crate::{CudaBuffer, CudaError, CudaResult};
use rullur_core::DataType;
use std::ptr;

/// RoPE cache for precomputed cos/sin values
pub struct RoPECache {
    cos_cache: CudaBuffer<f32>,
    sin_cache: CudaBuffer<f32>,
    max_seq_len: usize,
    rotary_dim: usize,
    dtype: DataType,
}

impl RoPECache {
    /// Create and precompute RoPE cache
    pub fn new(
        max_seq_len: usize,
        rotary_dim: usize,
        base: f32,
        dtype: DataType,
    ) -> CudaResult<Self> {
        let cache_size = max_seq_len * (rotary_dim / 2);

        let mut cos_cache = CudaBuffer::new(cache_size)?;
        let mut sin_cache = CudaBuffer::new(cache_size)?;

        // Precompute cos/sin values
        unsafe {
            match dtype {
                DataType::F32 => {
                    precompute_rope_cache_fp32_launch(
                        cos_cache.as_mut_ptr(),
                        sin_cache.as_mut_ptr(),
                        max_seq_len as i32,
                        rotary_dim as i32,
                        base,
                        ptr::null_mut(),
                    );
                }
                DataType::F16 => {
                    precompute_rope_cache_fp16_launch(
                        cos_cache.as_mut_ptr() as *mut std::ffi::c_void,
                        sin_cache.as_mut_ptr() as *mut std::ffi::c_void,
                        max_seq_len as i32,
                        rotary_dim as i32,
                        base,
                        ptr::null_mut(),
                    );
                }
                DataType::BF16 => {
                    precompute_rope_cache_bf16_launch(
                        cos_cache.as_mut_ptr() as *mut std::ffi::c_void,
                        sin_cache.as_mut_ptr() as *mut std::ffi::c_void,
                        max_seq_len as i32,
                        rotary_dim as i32,
                        base,
                        ptr::null_mut(),
                    );
                }
                _ => {
                    return Err(CudaError::UnsupportedDataType(format!(
                        "RoPE supports F32, F16, BF16; got {:?}",
                        dtype
                    )));
                }
            }
        }

        crate::check_cuda_error()?;

        Ok(Self {
            cos_cache,
            sin_cache,
            max_seq_len,
            rotary_dim,
            dtype,
        })
    }

    /// Get cos cache pointer
    pub fn cos_ptr(&self) -> *const f32 {
        self.cos_cache.as_ptr()
    }

    /// Get sin cache pointer
    pub fn sin_ptr(&self) -> *const f32 {
        self.sin_cache.as_ptr()
    }

    /// Get maximum sequence length
    pub fn max_seq_len(&self) -> usize {
        self.max_seq_len
    }

    /// Get rotary dimension
    pub fn rotary_dim(&self) -> usize {
        self.rotary_dim
    }
}

/// RoPE operator
pub struct RoPE {
    cache: RoPECache,
}

impl RoPE {
    /// Create new RoPE operator with precomputed cache
    pub fn new(
        max_seq_len: usize,
        rotary_dim: usize,
        base: f32,
        dtype: DataType,
    ) -> CudaResult<Self> {
        let cache = RoPECache::new(max_seq_len, rotary_dim, base, dtype)?;
        Ok(Self { cache })
    }

    /// Apply RoPE to input tensor
    ///
    /// # Arguments
    ///
    /// * `input` - Input tensor [batch, seq_len, num_heads, head_dim] on GPU
    /// * `output` - Output tensor [batch, seq_len, num_heads, head_dim] on GPU
    /// * `batch_size` - Batch size
    /// * `seq_len` - Sequence length (must be <= max_seq_len)
    /// * `num_heads` - Number of attention heads
    /// * `head_dim` - Full head dimension (may be larger than rotary_dim)
    /// * `stream` - CUDA stream (None for default)
    ///
    /// # Safety
    ///
    /// All pointers must be valid device pointers.
    pub unsafe fn forward(
        &self,
        input: *const u8,
        output: *mut u8,
        batch_size: i32,
        seq_len: i32,
        num_heads: i32,
        head_dim: i32,
        stream: Option<CudaStreamT>,
    ) -> CudaResult<()> {
        if seq_len as usize > self.cache.max_seq_len {
            return Err(CudaError::InvalidArgument(format!(
                "Sequence length {} exceeds max_seq_len {}",
                seq_len, self.cache.max_seq_len
            )));
        }

        let stream = stream.unwrap_or(ptr::null_mut());
        let rotary_dim = self.cache.rotary_dim as i32;

        match self.cache.dtype {
            DataType::F32 => {
                launch_rope_fp32(
                    input as *const f32,
                    output as *mut f32,
                    self.cache.cos_ptr(),
                    self.cache.sin_ptr(),
                    batch_size,
                    seq_len,
                    num_heads,
                    head_dim,
                    rotary_dim,
                    stream,
                );
            }
            DataType::F16 => {
                launch_rope_fp16(
                    input as *const std::ffi::c_void,
                    output as *mut std::ffi::c_void,
                    self.cache.cos_ptr() as *const std::ffi::c_void,
                    self.cache.sin_ptr() as *const std::ffi::c_void,
                    batch_size,
                    seq_len,
                    num_heads,
                    head_dim,
                    rotary_dim,
                    stream,
                );
            }
            _ => unreachable!(),
        }

        crate::check_cuda_error()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    #[ignore] // Only run when CUDA is available
    fn test_rope_cache_creation() {
        let cache =
            RoPECache::new(2048, 64, 10000.0, DataType::F32).expect("Failed to create RoPE cache");

        assert_eq!(cache.max_seq_len(), 2048);
        assert_eq!(cache.rotary_dim(), 64);
    }

    #[test]
    #[ignore]
    fn test_rope_creation() {
        let rope = RoPE::new(2048, 64, 10000.0, DataType::F32).expect("Failed to create RoPE");

        assert_eq!(rope.cache.max_seq_len(), 2048);
    }
}
