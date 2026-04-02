//! Flash Attention 2
//!
//! Improved version of Flash Attention with:
//! - 2x reduction in non-matmul FLOPs
//! - Better parallelism (improved load balancing)
//! - Smaller block sizes for better GPU utilization
//!
//! Performance: ~2x faster than Flash Attention 1

#[cfg(feature = "cuda")]
use crate::{CudaBuffer, CudaResult, check_cuda_error};
use rullur_core::DataType;
#[cfg(feature = "cuda")]
use std::ptr;

#[cfg(feature = "cuda")]
#[link(name = "flash_attention_v2", kind = "static")]
extern "C" {
    fn flash_attention_v2_forward(
        Q: *const f32,
        K: *const f32,
        V: *const f32,
        O: *mut f32,
        l: *mut f32,
        m: *mut f32,
        batch: i32,
        num_heads: i32,
        seq_len: i32,
        head_dim: i32,
        scale: f32,
        causal: bool,
        stream: *mut std::ffi::c_void,
    );

    fn flash_attention_v2_forward_fp16(
        Q: *const std::ffi::c_void,
        K: *const std::ffi::c_void,
        V: *const std::ffi::c_void,
        O: *mut std::ffi::c_void,
        l: *mut f32,
        m: *mut f32,
        batch: i32,
        num_heads: i32,
        seq_len: i32,
        head_dim: i32,
        scale: f32,
        causal: bool,
        stream: *mut std::ffi::c_void,
    );
}

/// Flash Attention 2 configuration
#[derive(Debug, Clone)]
pub struct FlashAttentionV2Config {
    /// Enable causal masking (for autoregressive models)
    pub causal: bool,

    /// Attention scale factor (typically 1/sqrt(head_dim))
    pub scale: f32,

    /// Data type for computation
    pub dtype: DataType,
}

impl FlashAttentionV2Config {
    /// Create config with automatic scale calculation
    pub fn new(head_dim: usize, causal: bool, dtype: DataType) -> Self {
        Self {
            causal,
            scale: 1.0 / (head_dim as f32).sqrt(),
            dtype,
        }
    }

    /// Create config with manual scale
    pub fn with_scale(scale: f32, causal: bool, dtype: DataType) -> Self {
        Self {
            causal,
            scale,
            dtype,
        }
    }
}

/// Flash Attention 2 operator
///
/// Computes: O = softmax(Q @ K^T / sqrt(d)) @ V
///
/// Memory efficient: O(N) instead of O(N^2) for sequence length N.
/// Faster than FA1: ~2x speedup through better parallelism.
#[cfg(feature = "cuda")]
pub struct FlashAttentionV2 {
    config: FlashAttentionV2Config,
}

#[cfg(feature = "cuda")]
impl FlashAttentionV2 {
    /// Create new Flash Attention 2 operator
    pub fn new(config: FlashAttentionV2Config) -> Self {
        Self { config }
    }

    /// Forward pass
    ///
    /// # Arguments
    /// * `Q` - Query tensor [batch, num_heads, seq_len, head_dim]
    /// * `K` - Key tensor [batch, num_heads, seq_len, head_dim]
    /// * `V` - Value tensor [batch, num_heads, seq_len, head_dim]
    /// * `O` - Output tensor [batch, num_heads, seq_len, head_dim] (output)
    /// * `l` - Log-sum-exp statistics [batch, num_heads, seq_len] (optional, for backward)
    /// * `m` - Max statistics [batch, num_heads, seq_len] (optional, for backward)
    pub fn forward(
        &self,
        Q: &CudaBuffer<f32>,
        K: &CudaBuffer<f32>,
        V: &CudaBuffer<f32>,
        O: &mut CudaBuffer<f32>,
        l: Option<&mut CudaBuffer<f32>>,
        m: Option<&mut CudaBuffer<f32>>,
        batch: usize,
        num_heads: usize,
        seq_len: usize,
        head_dim: usize,
    ) -> CudaResult<()> {
        match self.config.dtype {
            DataType::F32 => {
                let l_ptr = l.map(|buf| buf.as_mut_ptr()).unwrap_or(ptr::null_mut());
                let m_ptr = m.map(|buf| buf.as_mut_ptr()).unwrap_or(ptr::null_mut());

                unsafe {
                    flash_attention_v2_forward(
                        Q.as_ptr(),
                        K.as_ptr(),
                        V.as_ptr(),
                        O.as_mut_ptr(),
                        l_ptr,
                        m_ptr,
                        batch as i32,
                        num_heads as i32,
                        seq_len as i32,
                        head_dim as i32,
                        self.config.scale,
                        self.config.causal,
                        ptr::null_mut(),
                    );
                }
            }
            DataType::F16 => {
                // For FP16, Q/K/V/O are stored as u16 (FP16 bits)
                let q_ptr = Q.as_ptr() as *const std::ffi::c_void;
                let k_ptr = K.as_ptr() as *const std::ffi::c_void;
                let v_ptr = V.as_ptr() as *const std::ffi::c_void;
                let o_ptr = O.as_mut_ptr() as *mut std::ffi::c_void;

                let l_ptr = l.map(|buf| buf.as_mut_ptr()).unwrap_or(ptr::null_mut());
                let m_ptr = m.map(|buf| buf.as_mut_ptr()).unwrap_or(ptr::null_mut());

                unsafe {
                    flash_attention_v2_forward_fp16(
                        q_ptr,
                        k_ptr,
                        v_ptr,
                        o_ptr,
                        l_ptr,
                        m_ptr,
                        batch as i32,
                        num_heads as i32,
                        seq_len as i32,
                        head_dim as i32,
                        self.config.scale,
                        self.config.causal,
                        ptr::null_mut(),
                    );
                }
            }
            _ => {
                return Err(crate::CudaError::UnsupportedDataType(format!(
                    "Flash Attention V2 only supports F32 and F16, got {:?}",
                    self.config.dtype
                )));
            }
        }

        check_cuda_error()
    }

    /// Get configuration
    pub fn config(&self) -> &FlashAttentionV2Config {
        &self.config
    }
}

/// Comparison between FA1 and FA2
pub struct FlashAttentionComparison;

impl FlashAttentionComparison {
    /// Expected speedup of FA2 over FA1
    pub fn expected_speedup() -> f32 {
        2.0
    }

    /// Key improvements in FA2
    pub fn improvements() -> Vec<&'static str> {
        vec![
            "2x reduction in non-matmul FLOPs",
            "Better parallelism across SMs",
            "Smaller block sizes (64x64 vs 128x128)",
            "Improved load balancing",
            "Fused online softmax update",
        ]
    }

    /// Memory usage (same as FA1)
    pub fn memory_usage_vs_standard(seq_len: usize) -> f32 {
        // Standard attention: O(N^2)
        // Flash Attention: O(N)
        seq_len as f32
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[cfg(feature = "cuda")]
    #[test]
    #[ignore] // Requires CUDA
    fn test_flash_attention_v2() {
        let batch = 2;
        let num_heads = 8;
        let seq_len = 128;
        let head_dim = 64;

        let total_size = batch * num_heads * seq_len * head_dim;

        // Create input data
        let q_host = vec![0.1f32; total_size];
        let k_host = vec![0.1f32; total_size];
        let v_host = vec![0.1f32; total_size];

        let mut q_dev = CudaBuffer::new(total_size).unwrap();
        let mut k_dev = CudaBuffer::new(total_size).unwrap();
        let mut v_dev = CudaBuffer::new(total_size).unwrap();
        let mut o_dev = CudaBuffer::new(total_size).unwrap();

        q_dev.copy_from_host(&q_host).unwrap();
        k_dev.copy_from_host(&k_host).unwrap();
        v_dev.copy_from_host(&v_host).unwrap();

        // Run Flash Attention V2
        let config = FlashAttentionV2Config::new(head_dim, false, DataType::F32);
        let fa2 = FlashAttentionV2::new(config);

        fa2.forward(
            &q_dev,
            &k_dev,
            &v_dev,
            &mut o_dev,
            None,
            None,
            batch,
            num_heads,
            seq_len,
            head_dim,
        )
        .unwrap();

        let mut o_host = vec![0.0f32; total_size];
        o_dev.copy_to_host(&mut o_host).unwrap();

        // Output should be non-zero
        assert!(o_host.iter().any(|&x| x != 0.0));
    }

    #[test]
    fn test_flash_attention_v2_config() {
        let config = FlashAttentionV2Config::new(64, true, DataType::F32);

        assert!(config.causal);
        assert!((config.scale - 0.125).abs() < 1e-6); // 1/sqrt(64) = 0.125
        assert_eq!(config.dtype, DataType::F32);
    }

    #[test]
    fn test_comparison_metrics() {
        assert_eq!(FlashAttentionComparison::expected_speedup(), 2.0);
        assert_eq!(FlashAttentionComparison::improvements().len(), 5);
    }
}
