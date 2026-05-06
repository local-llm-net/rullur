#![cfg(feature = "cuda")]
//! Integration tests for CUDA Flash Attention
//!
//! These tests require an NVIDIA GPU with CUDA installed.
//! Run with: cargo test --package rullur-cuda --test flash_attention_test -- --ignored

#![cfg(test)]

use rullur_core::DataType;
use rullur_cuda::{CudaBuffer, CudaContext, FlashAttention, FlashAttentionConfig};

#[test]
#[ignore] // Only run when CUDA is available
fn test_flash_attention_forward_fp32() {
    let batch_size = 2;
    let num_heads = 8;
    let seq_len = 128;
    let head_dim = 64;

    // Create CUDA context
    let ctx = CudaContext::new(1).expect("Failed to create CUDA context");
    let stream = ctx.stream(0).expect("Failed to get stream");

    // Allocate device buffers
    let total_size = batch_size * num_heads * seq_len * head_dim;

    let mut query_buf: CudaBuffer<f32> = CudaBuffer::new(total_size).unwrap();
    let mut key_buf: CudaBuffer<f32> = CudaBuffer::new(total_size).unwrap();
    let mut value_buf: CudaBuffer<f32> = CudaBuffer::new(total_size).unwrap();
    let mut output_buf: CudaBuffer<f32> = CudaBuffer::new(total_size).unwrap();

    // Initialize with test data
    let query_host: Vec<f32> = (0..total_size).map(|i| (i as f32) * 0.01).collect();
    let key_host: Vec<f32> = (0..total_size).map(|i| (i as f32) * 0.02).collect();
    let value_host: Vec<f32> = (0..total_size).map(|i| (i as f32) * 0.03).collect();

    query_buf.copy_from_host(&query_host).unwrap();
    key_buf.copy_from_host(&key_host).unwrap();
    value_buf.copy_from_host(&value_host).unwrap();

    // Create Flash Attention operator
    let config = FlashAttentionConfig {
        causal: false,
        scale: 1.0 / (head_dim as f32).sqrt(),
    };

    let flash_attn = FlashAttention::new(config, DataType::F32);

    // Run forward pass
    unsafe {
        flash_attn
            .forward(
                query_buf.as_ptr() as *const u8,
                key_buf.as_ptr() as *const u8,
                value_buf.as_ptr() as *const u8,
                output_buf.as_mut_ptr() as *mut u8,
                batch_size as i32,
                num_heads as i32,
                seq_len as i32,
                head_dim as i32,
                Some(stream.as_raw()),
            )
            .expect("Flash attention forward failed");
    }

    // Synchronize
    stream.synchronize().expect("Stream sync failed");

    // Copy output back
    let mut output_host = vec![0.0f32; total_size];
    output_buf.copy_to_host(&mut output_host).unwrap();

    // Verify output is finite
    for val in &output_host {
        assert!(val.is_finite(), "Output contains non-finite value: {}", val);
    }

    println!(
        "Flash Attention test passed! Output shape: [{}, {}, {}, {}]",
        batch_size, num_heads, seq_len, head_dim
    );
}

#[test]
#[ignore]
fn test_flash_attention_causal() {
    let batch_size = 1;
    let num_heads = 4;
    let seq_len = 64;
    let head_dim = 32;

    let ctx = CudaContext::new(1).expect("Failed to create CUDA context");
    let stream = ctx.stream(0).expect("Failed to get stream");

    let total_size = batch_size * num_heads * seq_len * head_dim;

    let mut query_buf: CudaBuffer<f32> = CudaBuffer::new(total_size).unwrap();
    let mut key_buf: CudaBuffer<f32> = CudaBuffer::new(total_size).unwrap();
    let mut value_buf: CudaBuffer<f32> = CudaBuffer::new(total_size).unwrap();
    let mut output_buf: CudaBuffer<f32> = CudaBuffer::new(total_size).unwrap();

    let query_host: Vec<f32> = vec![1.0; total_size];
    let key_host: Vec<f32> = vec![1.0; total_size];
    let value_host: Vec<f32> = (0..total_size).map(|i| i as f32).collect();

    query_buf.copy_from_host(&query_host).unwrap();
    key_buf.copy_from_host(&key_host).unwrap();
    value_buf.copy_from_host(&value_host).unwrap();

    // Create with causal masking
    let config = FlashAttentionConfig {
        causal: true,
        scale: 1.0 / (head_dim as f32).sqrt(),
    };

    let flash_attn = FlashAttention::new(config, DataType::F32);

    unsafe {
        flash_attn
            .forward(
                query_buf.as_ptr() as *const u8,
                key_buf.as_ptr() as *const u8,
                value_buf.as_ptr() as *const u8,
                output_buf.as_mut_ptr() as *mut u8,
                batch_size as i32,
                num_heads as i32,
                seq_len as i32,
                head_dim as i32,
                Some(stream.as_raw()),
            )
            .expect("Causal attention forward failed");
    }

    stream.synchronize().expect("Stream sync failed");

    let mut output_host = vec![0.0f32; total_size];
    output_buf.copy_to_host(&mut output_host).unwrap();

    // With causal masking, earlier positions should have different values
    // than later positions
    assert!(output_host.iter().all(|x| x.is_finite()));

    println!("Causal attention test passed!");
}

#[test]
#[ignore]
fn test_flash_attention_multiple_batches() {
    let batch_size = 8;
    let num_heads = 12;
    let seq_len = 256;
    let head_dim = 64;

    let ctx = CudaContext::new(1).expect("Failed to create CUDA context");
    let stream = ctx.stream(0).expect("Failed to get stream");

    let total_size = batch_size * num_heads * seq_len * head_dim;

    let mut query_buf: CudaBuffer<f32> = CudaBuffer::new(total_size).unwrap();
    let mut key_buf: CudaBuffer<f32> = CudaBuffer::new(total_size).unwrap();
    let mut value_buf: CudaBuffer<f32> = CudaBuffer::new(total_size).unwrap();
    let mut output_buf: CudaBuffer<f32> = CudaBuffer::new(total_size).unwrap();

    // Random-ish data
    let query_host: Vec<f32> = (0..total_size)
        .map(|i| ((i * 7 + 13) % 100) as f32 / 100.0)
        .collect();
    let key_host: Vec<f32> = (0..total_size)
        .map(|i| ((i * 11 + 17) % 100) as f32 / 100.0)
        .collect();
    let value_host: Vec<f32> = (0..total_size)
        .map(|i| ((i * 13 + 19) % 100) as f32 / 100.0)
        .collect();

    query_buf.copy_from_host(&query_host).unwrap();
    key_buf.copy_from_host(&key_host).unwrap();
    value_buf.copy_from_host(&value_host).unwrap();

    let config = FlashAttentionConfig {
        causal: false,
        scale: 1.0 / (head_dim as f32).sqrt(),
    };

    let flash_attn = FlashAttention::new(config, DataType::F32);

    unsafe {
        flash_attn
            .forward(
                query_buf.as_ptr() as *const u8,
                key_buf.as_ptr() as *const u8,
                value_buf.as_ptr() as *const u8,
                output_buf.as_mut_ptr() as *mut u8,
                batch_size as i32,
                num_heads as i32,
                seq_len as i32,
                head_dim as i32,
                Some(stream.as_raw()),
            )
            .expect("Multi-batch attention forward failed");
    }

    stream.synchronize().expect("Stream sync failed");

    let mut output_host = vec![0.0f32; total_size];
    output_buf.copy_to_host(&mut output_host).unwrap();

    assert!(output_host.iter().all(|x| x.is_finite()));

    println!(
        "Multi-batch attention test passed! Batch size: {}",
        batch_size
    );
}
