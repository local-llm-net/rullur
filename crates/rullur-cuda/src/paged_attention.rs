//! PagedAttention CUDA implementation
//!
//! Efficient attention with block-based KV cache layout.

#[cfg(feature = "cuda")]
use crate::CudaBackend;
use crate::{CudaError, CudaResult};
use std::os::raw::c_int;

/// PagedAttention operator (v1 fallback)
#[cfg(feature = "cuda")]
pub struct PagedAttention {
    pub num_heads: usize,
    pub head_dim: usize,
    pub num_blocks: usize,
    pub block_size: usize,
    pub scale: f32,
}

#[cfg(feature = "cuda")]
impl PagedAttention {
    pub fn new(num_heads: usize, head_dim: usize, num_blocks: usize, block_size: usize) -> Self {
        let scale = 1.0 / (head_dim as f32).sqrt();
        Self {
            num_heads,
            head_dim,
            num_blocks,
            block_size,
            scale,
        }
    }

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

        let expected_query_len = batch_size * self.num_heads * self.head_dim;
        if query.len() != expected_query_len {
            return Err(CudaError::InvalidArgument(format!(
                "Query shape mismatch: expected {}, got {}",
                expected_query_len,
                query.len()
            )));
        }
        if output.len() != expected_query_len {
            return Err(CudaError::InvalidArgument(format!(
                "Output shape mismatch: expected {}, got {}",
                expected_query_len,
                output.len()
            )));
        }

        let mut d_output = backend.allocate::<f32>(output.len())?;
        let d_query = backend.upload(query)?;
        let d_key_cache = backend.upload(key_cache)?;
        let d_value_cache = backend.upload(value_cache)?;
        let d_block_tables = backend.upload_i32(block_tables)?;
        let d_seq_lens = backend.upload_i32(seq_lens)?;

        unsafe {
            crate::ffi::launch_paged_attention_fp32(
                d_output.as_mut_ptr(),
                d_query.as_ptr(),
                d_key_cache.as_ptr(),
                d_value_cache.as_ptr(),
                d_block_tables.as_ptr(),
                d_seq_lens.as_ptr(),
                batch_size as c_int,
                layer_idx as c_int,
                self.num_heads as c_int,
                self.num_heads as c_int, // num_kv_heads (MHA wrapper: == num_heads)
                self.head_dim as c_int,
                self.num_blocks as c_int,
                max_num_blocks_per_seq as c_int,
                self.scale,
                backend.stream().as_ptr() as crate::ffi::CudaStreamT,
            );
        }

        backend.check_last_error()?;
        backend.download(&d_output, output)?;
        Ok(())
    }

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
        if output.len() != expected_query_len {
            return Err(CudaError::InvalidArgument(format!(
                "Output shape mismatch: expected {}, got {}",
                expected_query_len,
                output.len()
            )));
        }

        let mut d_output = backend.allocate::<f32>(output.len())?;
        let d_query = backend.upload(query)?;
        let d_key_cache = backend.upload(key_cache)?;
        let d_value_cache = backend.upload(value_cache)?;
        let d_block_tables = backend.upload_i32(block_tables)?;
        let d_seq_lens = backend.upload_i32(seq_lens)?;

        unsafe {
            crate::ffi::launch_paged_attention_v2_fp32(
                d_output.as_mut_ptr(),
                d_query.as_ptr(),
                d_key_cache.as_ptr(),
                d_value_cache.as_ptr(),
                d_block_tables.as_ptr(),
                d_seq_lens.as_ptr(),
                batch_size as c_int,
                layer_idx as c_int,
                self.num_heads as c_int,
                self.num_heads as c_int, // num_kv_heads (MHA wrapper: == num_heads)
                self.head_dim as c_int,
                self.num_blocks as c_int,
                max_num_blocks_per_seq as c_int,
                self.scale,
                self.block_size as c_int,
                backend.stream().as_ptr() as crate::ffi::CudaStreamT,
            );
        }

        backend.check_last_error()?;
        backend.download(&d_output, output)?;
        Ok(())
    }
}

/// PagedAttention v2 operator (high-performance)
#[cfg(feature = "cuda")]
pub struct PagedAttentionV2 {
    pub num_heads: usize,
    pub head_dim: usize,
    pub num_blocks: usize,
    pub block_size: usize,
    pub scale: f32,
}

#[cfg(feature = "cuda")]
impl PagedAttentionV2 {
    pub fn new(num_heads: usize, head_dim: usize, num_blocks: usize, block_size: usize) -> Self {
        let scale = 1.0 / (head_dim as f32).sqrt();
        Self {
            num_heads,
            head_dim,
            num_blocks,
            block_size,
            scale,
        }
    }

    pub fn forward(
        &self,
        output: &mut [f32],
        query: &[f32],
        key_cache: &[f32],
        value_cache: &[f32],
        block_tables: &[i32],
        seq_lens: &[i32],
        layer_idx: usize,
        use_split_kv: bool,
        num_splits: Option<usize>,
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
        if output.len() != expected_query_len {
            return Err(CudaError::InvalidArgument(format!(
                "Output shape mismatch: expected {}, got {}",
                expected_query_len,
                output.len()
            )));
        }

        let mut d_output = backend.allocate::<f32>(output.len())?;
        let d_query = backend.upload(query)?;
        let d_key_cache = backend.upload(key_cache)?;
        let d_value_cache = backend.upload(value_cache)?;
        let d_block_tables = backend.upload_i32(block_tables)?;
        let d_seq_lens = backend.upload_i32(seq_lens)?;

        unsafe {
            if use_split_kv {
                let splits = num_splits.unwrap_or(4) as c_int;
                crate::ffi::launch_paged_attention_v2_split_kv_fp32(
                    d_output.as_mut_ptr(),
                    d_query.as_ptr(),
                    d_key_cache.as_ptr(),
                    d_value_cache.as_ptr(),
                    d_block_tables.as_ptr(),
                    d_seq_lens.as_ptr(),
                    batch_size as c_int,
                    layer_idx as c_int,
                    self.num_heads as c_int,
                    self.num_heads as c_int, // num_kv_heads (MHA wrapper: == num_heads)
                    self.head_dim as c_int,
                    self.num_blocks as c_int,
                    max_num_blocks_per_seq as c_int,
                    self.scale,
                    self.block_size as c_int,
                    splits,
                    backend.stream().as_ptr() as crate::ffi::CudaStreamT,
                );
            } else {
                crate::ffi::launch_paged_attention_v2_fp32(
                    d_output.as_mut_ptr(),
                    d_query.as_ptr(),
                    d_key_cache.as_ptr(),
                    d_value_cache.as_ptr(),
                    d_block_tables.as_ptr(),
                    d_seq_lens.as_ptr(),
                    batch_size as c_int,
                    layer_idx as c_int,
                    self.num_heads as c_int,
                    self.num_heads as c_int, // num_kv_heads (MHA wrapper: == num_heads)
                    self.head_dim as c_int,
                    self.num_blocks as c_int,
                    max_num_blocks_per_seq as c_int,
                    self.scale,
                    self.block_size as c_int,
                    backend.stream().as_ptr() as crate::ffi::CudaStreamT,
                );
            }
        }

        backend.check_last_error()?;
        backend.download(&d_output, output)?;
        Ok(())
    }

    /// Forward pass for FP16 buffers (device pointers).
    pub fn forward_fp16(
        &self,
        output: *mut std::ffi::c_void,
        query: *const std::ffi::c_void,
        key_cache: *const std::ffi::c_void,
        value_cache: *const std::ffi::c_void,
        block_tables: *const c_int,
        seq_lens: *const c_int,
        batch_size: usize,
        max_num_blocks_per_seq: usize,
        layer_idx: usize,
        use_split_kv: bool,
        num_splits: Option<usize>,
        stream: *mut std::ffi::c_void,
    ) -> CudaResult<()> {
        unsafe {
            if use_split_kv {
                let splits = num_splits.unwrap_or(4) as c_int;
                crate::ffi::launch_paged_attention_v2_split_kv_fp16(
                    output,
                    query,
                    key_cache,
                    value_cache,
                    block_tables,
                    seq_lens,
                    batch_size as c_int,
                    layer_idx as c_int,
                    self.num_heads as c_int,
                    self.num_heads as c_int, // num_kv_heads (MHA wrapper: == num_heads)
                    self.head_dim as c_int,
                    self.num_blocks as c_int,
                    max_num_blocks_per_seq as c_int,
                    self.scale,
                    self.block_size as c_int,
                    splits,
                    stream as crate::ffi::CudaStreamT,
                );
            } else {
                crate::ffi::launch_paged_attention_v2_fp16(
                    output,
                    query,
                    key_cache,
                    value_cache,
                    block_tables,
                    seq_lens,
                    batch_size as c_int,
                    layer_idx as c_int,
                    self.num_heads as c_int,
                    self.num_heads as c_int, // num_kv_heads (MHA wrapper: == num_heads)
                    self.head_dim as c_int,
                    self.num_blocks as c_int,
                    max_num_blocks_per_seq as c_int,
                    self.scale,
                    self.block_size as c_int,
                    stream as crate::ffi::CudaStreamT,
                );
            }
        }
        Ok(())
    }

    /// Forward pass for BF16 buffers (device pointers).
    pub fn forward_bf16(
        &self,
        output: *mut std::ffi::c_void,
        query: *const std::ffi::c_void,
        key_cache: *const std::ffi::c_void,
        value_cache: *const std::ffi::c_void,
        block_tables: *const c_int,
        seq_lens: *const c_int,
        batch_size: usize,
        max_num_blocks_per_seq: usize,
        layer_idx: usize,
        use_split_kv: bool,
        num_splits: Option<usize>,
        stream: *mut std::ffi::c_void,
    ) -> CudaResult<()> {
        unsafe {
            if use_split_kv {
                let splits = num_splits.unwrap_or(4) as c_int;
                crate::ffi::launch_paged_attention_v2_split_kv_bf16(
                    output,
                    query,
                    key_cache,
                    value_cache,
                    block_tables,
                    seq_lens,
                    batch_size as c_int,
                    layer_idx as c_int,
                    self.num_heads as c_int,
                    self.num_heads as c_int, // num_kv_heads (MHA wrapper: == num_heads)
                    self.head_dim as c_int,
                    self.num_blocks as c_int,
                    max_num_blocks_per_seq as c_int,
                    self.scale,
                    self.block_size as c_int,
                    splits,
                    stream as crate::ffi::CudaStreamT,
                );
            } else {
                crate::ffi::launch_paged_attention_v2_bf16(
                    output,
                    query,
                    key_cache,
                    value_cache,
                    block_tables,
                    seq_lens,
                    batch_size as c_int,
                    layer_idx as c_int,
                    self.num_heads as c_int,
                    self.num_heads as c_int, // num_kv_heads (MHA wrapper: == num_heads)
                    self.head_dim as c_int,
                    self.num_blocks as c_int,
                    max_num_blocks_per_seq as c_int,
                    self.scale,
                    self.block_size as c_int,
                    stream as crate::ffi::CudaStreamT,
                );
            }
        }
        Ok(())
    }
}

/// Benchmark comparison between PagedAttention v1 and v2
#[cfg(feature = "cuda")]
pub struct PagedAttentionComparison;

#[cfg(feature = "cuda")]
impl PagedAttentionComparison {
    pub fn benchmark(
        num_heads: usize,
        head_dim: usize,
        num_blocks: usize,
        block_size: usize,
        batch_size: usize,
        seq_len: usize,
        backend: &CudaBackend,
    ) -> CudaResult<(std::time::Duration, std::time::Duration)> {
        use std::time::Instant;

        let query = vec![1.0f32; batch_size * num_heads * head_dim];
        let key_cache = vec![0.5f32; 1 * num_blocks * block_size * num_heads * head_dim];
        let value_cache = vec![0.5f32; 1 * num_blocks * block_size * num_heads * head_dim];
        let max_blocks_per_seq = (seq_len + block_size - 1) / block_size;
        let block_tables: Vec<i32> = (0..batch_size * max_blocks_per_seq)
            .map(|i| (i % num_blocks) as i32)
            .collect();
        let seq_lens = vec![seq_len as i32; batch_size];

        let mut output_v1 = vec![0.0f32; batch_size * num_heads * head_dim];
        let mut output_v2 = vec![0.0f32; batch_size * num_heads * head_dim];

        let v1 = PagedAttention::new(num_heads, head_dim, num_blocks, block_size);
        let v2 = PagedAttentionV2::new(num_heads, head_dim, num_blocks, block_size);

        // Warmup
        v1.forward(
            &mut output_v1,
            &query,
            &key_cache,
            &value_cache,
            &block_tables,
            &seq_lens,
            0,
            backend,
        )?;
        v2.forward(
            &mut output_v2,
            &query,
            &key_cache,
            &value_cache,
            &block_tables,
            &seq_lens,
            0,
            false,
            None,
            backend,
        )?;

        // Benchmark v1
        let start = Instant::now();
        for _ in 0..10 {
            v1.forward(
                &mut output_v1,
                &query,
                &key_cache,
                &value_cache,
                &block_tables,
                &seq_lens,
                0,
                backend,
            )?;
        }
        backend
            .synchronize()
            .map_err(|e| CudaError::Runtime(e.to_string()))?;
        let v1_time = start.elapsed() / 10;

        // Benchmark v2
        let start = Instant::now();
        for _ in 0..10 {
            v2.forward(
                &mut output_v2,
                &query,
                &key_cache,
                &value_cache,
                &block_tables,
                &seq_lens,
                0,
                false,
                None,
                backend,
            )?;
        }
        backend
            .synchronize()
            .map_err(|e| CudaError::Runtime(e.to_string()))?;
        let v2_time = start.elapsed() / 10;

        Ok((v1_time, v2_time))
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
    fn test_paged_attention_v2_creation() {
        let op = PagedAttentionV2::new(8, 64, 100, 16);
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

        let mut output = vec![0.0f32; batch_size * 8 * 64];
        let query = vec![1.0f32; batch_size * 8 * 64];
        let key_cache = vec![0.5f32; 1 * 100 * 16 * 8 * 64];
        let value_cache = vec![0.5f32; 1 * 100 * 16 * 8 * 64];
        let block_tables = vec![0i32, 1, 0, 1];
        let seq_lens = vec![seq_len as i32; batch_size];

        op.forward(
            &mut output,
            &query,
            &key_cache,
            &value_cache,
            &block_tables,
            &seq_lens,
            0,
            &backend,
        )
        .unwrap();

        assert!(output.iter().any(|&x| x != 0.0));
    }

    #[test]
    #[ignore] // Requires GPU
    fn test_paged_attention_v2_forward() {
        let backend = CudaBackend::new(0).unwrap();
        let op = PagedAttentionV2::new(8, 64, 100, 16);

        let batch_size = 2;
        let seq_len = 32;

        let mut output = vec![0.0f32; batch_size * 8 * 64];
        let query = vec![1.0f32; batch_size * 8 * 64];
        let key_cache = vec![0.5f32; 1 * 100 * 16 * 8 * 64];
        let value_cache = vec![0.5f32; 1 * 100 * 16 * 8 * 64];
        let block_tables = vec![0i32, 1, 0, 1];
        let seq_lens = vec![seq_len as i32; batch_size];

        op.forward(
            &mut output,
            &query,
            &key_cache,
            &value_cache,
            &block_tables,
            &seq_lens,
            0,
            false,
            None,
            &backend,
        )
        .unwrap();

        assert!(output.iter().any(|&x| x != 0.0));
    }
}
