//! Safe Rust wrapper for Flash Attention CUDA kernels

use crate::ffi::{
    launch_flash_attention_fp16, launch_flash_attention_fp32, CudaStreamT,
};
use crate::{CudaError, CudaResult};
use rullur_core::{DataType, Result};
use std::ptr;

/// Flash Attention configuration
#[derive(Debug, Clone, Copy)]
pub struct FlashAttentionConfig {
    /// Whether to use causal masking
    pub causal: bool,

    /// Softmax scale (typically 1/sqrt(head_dim))
    pub scale: f32,
}

impl Default for FlashAttentionConfig {
    fn default() -> Self {
        Self {
            causal: false,
            scale: 1.0,
        }
    }
}

/// Flash Attention CUDA kernel wrapper
pub struct FlashAttention {
    config: FlashAttentionConfig,
    dtype: DataType,
}

impl FlashAttention {
    /// Create new Flash Attention operator
    pub fn new(config: FlashAttentionConfig, dtype: DataType) -> Self {
        Self { config, dtype }
    }

    /// Forward pass
    ///
    /// # Arguments
    ///
    /// * `query` - Query tensor [batch, num_heads, seq_len, head_dim] on GPU
    /// * `key` - Key tensor [batch, num_heads, seq_len, head_dim] on GPU
    /// * `value` - Value tensor [batch, num_heads, seq_len, head_dim] on GPU
    /// * `output` - Output tensor [batch, num_heads, seq_len, head_dim] on GPU
    /// * `batch_size` - Batch size
    /// * `num_heads` - Number of attention heads
    /// * `seq_len` - Sequence length
    /// * `head_dim` - Head dimension
    /// * `stream` - CUDA stream (None for default stream)
    pub unsafe fn forward(
        &self,
        query: *const u8,
        key: *const u8,
        value: *const u8,
        output: *mut u8,
        batch_size: i32,
        num_heads: i32,
        seq_len: i32,
        head_dim: i32,
        stream: Option<CudaStreamT>,
    ) -> CudaResult<()> {
        let stream = stream.unwrap_or(ptr::null_mut());

        match self.dtype {
            DataType::F32 => {
                launch_flash_attention_fp32(
                    query as *const f32,
                    key as *const f32,
                    value as *const f32,
                    output as *mut f32,
                    batch_size,
                    num_heads,
                    seq_len,
                    head_dim,
                    self.config.scale,
                    self.config.causal,
                    stream,
                );
            }
            DataType::F16 => {
                launch_flash_attention_fp16(
                    query as *const std::ffi::c_void,
                    key as *const std::ffi::c_void,
                    value as *const std::ffi::c_void,
                    output as *mut std::ffi::c_void,
                    batch_size,
                    num_heads,
                    seq_len,
                    head_dim,
                    self.config.scale,
                    self.config.causal,
                    stream,
                );
            }
            _ => {
                return Err(CudaError::UnsupportedDataType(format!(
                    "Flash Attention only supports F32 and F16, got {:?}",
                    self.dtype
                )));
            }
        }

        crate::check_cuda_error()?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_flash_attention_config() {
        let config = FlashAttentionConfig {
            causal: true,
            scale: 0.125,
        };

        let flash_attn = FlashAttention::new(config, DataType::F32);
        assert_eq!(flash_attn.config.causal, true);
        assert_eq!(flash_attn.config.scale, 0.125);
    }

    #[test]
    fn test_default_config() {
        let config = FlashAttentionConfig::default();
        assert_eq!(config.causal, false);
        assert_eq!(config.scale, 1.0);
    }
}
