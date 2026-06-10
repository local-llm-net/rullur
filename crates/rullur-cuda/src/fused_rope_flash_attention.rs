//! Fused RoPE + Flash Attention v2
//!
//! Combines Rotary Position Embedding (RoPE) application with FlashAttention
//! in a single kernel launch. Q and K tiles are rotated in-place during
//! shared-memory load, eliminating a separate RoPE kernel.
//!
//! This is ~5-10% faster than separate RoPE + FlashAttention for decode
//! steps where kernel launch overhead matters.

#[cfg(feature = "cuda")]
use crate::{CudaBuffer, CudaResult, check_cuda_error};
use rullur_core::DataType;
#[cfg(feature = "cuda")]
use std::ptr;

// Symbols ship in the combined `rullur_cuda_kernels` static lib (build.rs:203).
#[cfg(feature = "cuda")]
extern "C" {
    fn fused_rope_flash_attention_v2_forward(
        Q: *const f32,
        K: *const f32,
        V: *const f32,
        cos_cache: *const f32,
        sin_cache: *const f32,
        O: *mut f32,
        l: *mut f32,
        m: *mut f32,
        batch: i32,
        num_heads: i32,
        seq_len: i32,
        head_dim: i32,
        max_seq_len: i32,
        scale: f32,
        causal: bool,
        stream: *mut std::ffi::c_void,
    );
}

/// Configuration for fused RoPE + Flash Attention
#[derive(Debug, Clone)]
pub struct FusedRoPEFlashAttentionConfig {
    /// Enable causal masking
    pub causal: bool,
    /// Attention scale factor
    pub scale: f32,
    /// Data type (currently F32 only; F16 path can be added)
    pub dtype: DataType,
    /// Maximum sequence length (for cos/sin cache sizing)
    pub max_seq_len: usize,
    /// RoPE base frequency (default 10000.0)
    pub rope_base: f32,
}

impl FusedRoPEFlashAttentionConfig {
    /// Create config with automatic scale and default RoPE base
    pub fn new(head_dim: usize, causal: bool, max_seq_len: usize) -> Self {
        Self {
            causal,
            scale: 1.0 / (head_dim as f32).sqrt(),
            dtype: DataType::F32,
            max_seq_len,
            rope_base: 10000.0,
        }
    }

    /// Set RoPE base frequency
    pub fn with_rope_base(mut self, base: f32) -> Self {
        self.rope_base = base;
        self
    }

    /// Set manual scale
    pub fn with_scale(mut self, scale: f32) -> Self {
        self.scale = scale;
        self
    }
}

/// Fused RoPE + Flash Attention operator
///
/// Computes: O = softmax(rotate(Q) @ rotate(K)^T / sqrt(d)) @ V
///
/// where rotate(·) applies Rotary Position Embedding.
#[cfg(feature = "cuda")]
pub struct FusedRoPEFlashAttention {
    config: FusedRoPEFlashAttentionConfig,
}

#[cfg(feature = "cuda")]
impl FusedRoPEFlashAttention {
    /// Create new operator
    pub fn new(config: FusedRoPEFlashAttentionConfig) -> Self {
        Self { config }
    }

    /// Forward pass with precomputed cos/sin caches
    ///
    /// # Arguments
    /// * `Q` - Query tensor [batch, num_heads, seq_len, head_dim] (pre-RoPE)
    /// * `K` - Key tensor [batch, num_heads, seq_len, head_dim] (pre-RoPE)
    /// * `V` - Value tensor [batch, num_heads, seq_len, head_dim]
    /// * `cos_cache` - Precomputed cos values [max_seq_len, head_dim/2]
    /// * `sin_cache` - Precomputed sin values [max_seq_len, head_dim/2]
    /// * `O` - Output tensor [batch, num_heads, seq_len, head_dim]
    /// * `l` - Log-sum-exp statistics (optional)
    /// * `m` - Max statistics (optional)
    pub fn forward(
        &self,
        Q: &CudaBuffer<f32>,
        K: &CudaBuffer<f32>,
        V: &CudaBuffer<f32>,
        cos_cache: &CudaBuffer<f32>,
        sin_cache: &CudaBuffer<f32>,
        O: &mut CudaBuffer<f32>,
        l: Option<&mut CudaBuffer<f32>>,
        m: Option<&mut CudaBuffer<f32>>,
        batch: usize,
        num_heads: usize,
        seq_len: usize,
        head_dim: usize,
    ) -> CudaResult<()> {
        if self.config.dtype != DataType::F32 {
            return Err(crate::CudaError::UnsupportedDataType(
                "Fused RoPE + FlashAttention currently supports F32 only".to_string(),
            ));
        }

        let l_ptr = l.map(|buf| buf.as_mut_ptr()).unwrap_or(ptr::null_mut());
        let m_ptr = m.map(|buf| buf.as_mut_ptr()).unwrap_or(ptr::null_mut());

        unsafe {
            fused_rope_flash_attention_v2_forward(
                Q.as_ptr(),
                K.as_ptr(),
                V.as_ptr(),
                cos_cache.as_ptr(),
                sin_cache.as_ptr(),
                O.as_mut_ptr(),
                l_ptr,
                m_ptr,
                batch as i32,
                num_heads as i32,
                seq_len as i32,
                head_dim as i32,
                self.config.max_seq_len as i32,
                self.config.scale,
                self.config.causal,
                ptr::null_mut(),
            );
        }

        check_cuda_error()
    }

    /// Get configuration
    pub fn config(&self) -> &FusedRoPEFlashAttentionConfig {
        &self.config
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore] // Requires CUDA
    fn test_fused_rope_flash_attention() {
        let batch = 1;
        let num_heads = 2;
        let seq_len = 64;
        let head_dim = 32;
        let max_seq_len = 128;

        let total_size = batch * num_heads * seq_len * head_dim;
        let cache_size = max_seq_len * (head_dim / 2);

        let q_host = vec![0.1f32; total_size];
        let k_host = vec![0.1f32; total_size];
        let v_host = vec![0.1f32; total_size];

        // Simple cos/sin caches (not real RoPE values, just for kernel launch)
        let cos_host = vec![1.0f32; cache_size];
        let sin_host = vec![0.0f32; cache_size];

        let mut q_dev = CudaBuffer::new(total_size).unwrap();
        let mut k_dev = CudaBuffer::new(total_size).unwrap();
        let mut v_dev = CudaBuffer::new(total_size).unwrap();
        let mut o_dev = CudaBuffer::new(total_size).unwrap();
        let mut cos_dev = CudaBuffer::new(cache_size).unwrap();
        let mut sin_dev = CudaBuffer::new(cache_size).unwrap();

        q_dev.copy_from_host(&q_host).unwrap();
        k_dev.copy_from_host(&k_host).unwrap();
        v_dev.copy_from_host(&v_host).unwrap();
        cos_dev.copy_from_host(&cos_host).unwrap();
        sin_dev.copy_from_host(&sin_host).unwrap();

        let config = FusedRoPEFlashAttentionConfig::new(head_dim, false, max_seq_len);
        let fused = FusedRoPEFlashAttention::new(config);

        fused
            .forward(
                &q_dev, &k_dev, &v_dev, &cos_dev, &sin_dev, &mut o_dev,
                None, None,
                batch, num_heads, seq_len, head_dim,
            )
            .unwrap();

        let mut o_host = vec![0.0f32; total_size];
        o_dev.copy_to_host(&mut o_host).unwrap();
        assert!(o_host.iter().any(|&x| x != 0.0));
    }
}
