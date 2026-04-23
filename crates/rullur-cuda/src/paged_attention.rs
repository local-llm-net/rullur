//! PagedAttention CUDA implementation
//!
//! Efficient attention with block-based KV cache layout.

use crate::{CudaResult, CudaError};
#[cfg(feature = "cuda")]
use crate::CudaBackend;
use std::os::raw::{c_int, c_float};

#[cfg(feature = "cuda")]
#[link(name = "cuda_kernels", kind = "static")]
extern "C" {
    fn launch_paged_attention_fp32(
        output: *mut f32,
        query: *const f32,
        key_cache: *const f32,
        value_cache: *const f32,
        block_tables: *const c_int,
        seq_lens: *const c_int,
        batch_size: c_int,
        layer_idx: c_int,
        num_heads: c_int,
        head_dim: c_int,
        num_blocks: c_int,
        max_num_blocks_per_seq: c_int,
        scale: c_float,
        stream: *mut std::ffi::c_void,
    );

    fn launch_paged_attention_v2_fp32(
        output: *mut f32,
        query: *const f32,
        key_cache: *const f32,
        value_cache: *const f32,
        block_tables: *const c_int,
        seq_lens: *const c_int,
        batch_size: c_int,
        layer_idx: c_int,
        num_heads: c_int,
        head_dim: c_int,
        num_blocks: c_int,
        max_num_blocks_per_seq: c_int,
        scale: c_float,
        stream: *mut std::ffi::c_void,
    );

    fn launch_paged_attention_v2_fp16(
        output: *mut std::ffi::c_void,
        query: *const std::ffi::c_void,
        key_cache: *const std::ffi::c_void,
        value_cache: *const std::ffi::c_void,
        block_tables: *const c_int,
        seq_lens: *const c_int,
        batch_size: c_int,
        layer_idx: c_int,
        num_heads: c_int,
        head_dim: c_int,
        num_blocks: c_int,
        max_num_blocks_per_seq: c_int,
        scale: c_float,
        stream: *mut std::ffi::c_void,
    );
}

/// PagedAttention operator
#[cfg(feature = "cuda")]
pub struct PagedAttention {
    num_heads: usize,
    head_dim: usize,
    num_blocks: usize,
    block_size: usize,
    scale: f32,
}

#[cfg(feature = "cuda")]
impl PagedAttention {
    /// Create new PagedAttention operator
    pub fn new(
        num_heads: usize,
        head_dim: usize,
        num_blocks: usize,
        block_size: usize,
    ) -> Self {
        let scale = 1.0 / (head_dim as f32).sqrt();

        Self {
            num_heads,
            head_dim,
            num_blocks,
            block_size,
            scale,
        }
    }

    /// Forward pass
    ///
    /// # Arguments
    ///
    /// * `output` - Output tensor [batch_size, num_heads, head_dim]
    /// * `query` - Query tensor [batch_size, num_heads, head_dim]
    /// * `key_cache` - Key cache [num_layers, num_blocks, block_size, num_heads * head_dim]
    /// * `value_cache` - Value cache [num_layers, num_blocks, block_size, num_heads * head_dim]
    /// * `block_tables` - Block table [batch_size, max_num_blocks_per_seq]
    /// * `seq_lens` - Sequence lengths [batch_size]
    /// * `layer_idx` - Current layer index
    /// * `backend` - CUDA backend
    pub fn forward(
        &self,
        output: &mut [f32],
        query: &[f32],
        key_cache: &[f32],
        value_cache: &[f32],
        block_tables: &[i32],
        seq_lens: &[i32],
        layer_idx: usize,
        backend: &CudaBackend,
    ) -> CudaResult<()> {
        let batch_size = seq_lens.len();
        let max_num_blocks_per_seq = block_tables.len() / batch_size;

        // Validate shapes
        let expected_query_len = batch_size * self.num_heads * self.head_dim;
        let expected_output_len = batch_size * self.num_heads * self.head_dim;

        if query.len() != expected_query_len {
            return Err(CudaError::InvalidArgument(format!(
                "Query shape mismatch: expected {}, got {}",
                expected_query_len,
                query.len()
            )));
        }

        if output.len() != expected_output_len {
            return Err(CudaError::InvalidArgument(format!(
                "Output shape mismatch: expected {}, got {}",
                expected_output_len,
                output.len()
            )));
        }

        // Allocate GPU memory
        let mut d_output = backend.allocate::<f32>(output.len())?;
        let d_query = backend.upload(query)?;
        let d_key_cache = backend.upload(key_cache)?;
        let d_value_cache = backend.upload(value_cache)?;
        let d_block_tables = backend.upload_i32(block_tables)?;
        let d_seq_lens = backend.upload_i32(seq_lens)?;

        // Launch kernel
        unsafe {
            launch_paged_attention_fp32(
                d_output.as_mut_ptr(),
                d_query.as_ptr(),
                d_key_cache.as_ptr(),
                d_value_cache.as_ptr(),
                d_block_tables.as_ptr(),
                d_seq_lens.as_ptr(),
                batch_size as c_int,
                layer_idx as c_int,
                self.num_heads as c_int,
                self.head_dim as c_int,
                self.num_blocks as c_int,
                max_num_blocks_per_seq as c_int,
                self.scale,
                backend.stream().as_ptr(),
            );
        }

        backend.check_last_error()?;

        // Download result
        backend.download(&d_output, output)?;

        Ok(())
    }

    /// Forward pass using PagedAttention v2 (higher performance)
    pub fn forward_v2(
        &self,
        output: &mut [f32],
        query: &[f32],
        key_cache: &[f32],
        value_cache: &[f32],
        block_tables: &[i32],
        seq_lens: &[i32],
        layer_idx: usize,
        backend: &CudaBackend,
    ) -> CudaResult<()> {
        let batch_size = seq_lens.len();
        let max_num_blocks_per_seq = block_tables.len() / batch_size;

        let expected_query_len = batch_size * self.num_heads * self.head_dim;
        if query.len() != expected_query_len {
            return Err(CudaError::InvalidArgument(format!(
                "Query shape mismatch: expected {}, got {}",
                expected_query_len,
                query.len()
            )));
        }

        let mut d_output = backend.allocate::<f32>(output.len())?;
        let d_query = backend.upload(query)?;
        let d_key_cache = backend.upload(key_cache)?;
        let d_value_cache = backend.upload(value_cache)?;
        let d_block_tables = backend.upload_i32(block_tables)?;
        let d_seq_lens = backend.upload_i32(seq_lens)?;

        unsafe {
            launch_paged_attention_v2_fp32(
                d_output.as_mut_ptr(),
                d_query.as_ptr(),
                d_key_cache.as_ptr(),
                d_value_cache.as_ptr(),
                d_block_tables.as_ptr(),
                d_seq_lens.as_ptr(),
                batch_size as c_int,
                layer_idx as c_int,
                self.num_heads as c_int,
                self.head_dim as c_int,
                self.num_blocks as c_int,
                max_num_blocks_per_seq as c_int,
                self.scale,
                backend.stream().as_ptr(),
            );
        }

        backend.check_last_error()?;
        backend.download(&d_output, output)?;
        Ok(())
    }
}

#[cfg(all(test, feature = "cuda"))]
mod tests {
    use super::*;

    #[test]
    fn test_paged_attention_creation() {
        let op = PagedAttention::new(8, 64, 100, 16);
        assert_eq!(op.num_heads, 8);
        assert_eq!(op.head_dim, 64);
        assert_eq!(op.num_blocks, 100);
        assert_eq!(op.block_size, 16);
    }

    #[test]
    #[ignore] // Requires GPU
    fn test_paged_attention_forward() {
        let backend = CudaBackend::new(0).unwrap();
        let op = PagedAttention::new(8, 64, 100, 16);

        let batch_size = 2;
        let seq_len = 32;

        // Create test data
        let mut output = vec![0.0f32; batch_size * 8 * 64];
        let query = vec![1.0f32; batch_size * 8 * 64];

        // Key/Value cache: [1 layer, 100 blocks, 16 tokens/block, 8*64 features]
        let key_cache = vec![0.5f32; 1 * 100 * 16 * 8 * 64];
        let value_cache = vec![0.5f32; 1 * 100 * 16 * 8 * 64];

        // Block tables: each sequence uses blocks [0, 1]
        let block_tables = vec![0i32, 1, 0, 1]; // [batch_size, max_blocks=2]
        let seq_lens = vec![seq_len as i32; batch_size];

        op.forward(
            &mut output,
            &query,
            &key_cache,
            &value_cache,
            &block_tables,
            &seq_lens,
            0, // layer_idx
            &backend,
        )
        .unwrap();

        // Output should be non-zero
        assert!(output.iter().any(|&x| x != 0.0));
    }
}
