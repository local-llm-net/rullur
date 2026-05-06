#![cfg(feature = "rocm")]
//! Correctness Tests: ROCm vs CPU
//!
//! Validates that ROCm kernels produce correct results by comparing
//! against CPU reference implementations.
//!
//! Run with: cargo test --package rullur-rocm --features rocm -- --ignored

use approx::assert_relative_eq;
use rullur_rocm::{ffi, HipContext, HipDeviceMemory};

const EPSILON: f32 = 1e-3; // Tolerance for floating point comparison

// ============================================================================
// Helper Functions
// ============================================================================

fn generate_random_f32(size: usize) -> Vec<f32> {
    (0..size).map(|i| (i as f32 * 0.01).sin()).collect()
}

fn copy_to_device(data: &[f32]) -> HipDeviceMemory {
    let mut d_mem = HipDeviceMemory::allocate(data.len() * 4).unwrap();
    d_mem.copy_from_host(bytemuck::cast_slice(data)).unwrap();
    d_mem
}

fn copy_from_device(d_mem: &HipDeviceMemory, size: usize) -> Vec<f32> {
    let mut result = vec![0.0f32; size];
    d_mem
        .copy_to_host(bytemuck::cast_slice_mut(&mut result))
        .unwrap();
    result
}

// ============================================================================
// Flash Attention Correctness
// ============================================================================

fn flash_attention_cpu(
    q: &[f32],
    k: &[f32],
    v: &[f32],
    batch_size: usize,
    num_heads: usize,
    seq_len: usize,
    head_dim: usize,
    causal: bool,
) -> Vec<f32> {
    let scale = 1.0 / (head_dim as f32).sqrt();
    let mut output = vec![0.0f32; batch_size * num_heads * seq_len * head_dim];

    for b in 0..batch_size {
        for h in 0..num_heads {
            for i in 0..seq_len {
                // Compute attention scores
                let mut scores = vec![0.0f32; seq_len];
                for j in 0..seq_len {
                    if causal && j > i {
                        scores[j] = f32::NEG_INFINITY;
                    } else {
                        let mut dot = 0.0f32;
                        for d in 0..head_dim {
                            let q_idx = ((b * num_heads + h) * seq_len + i) * head_dim + d;
                            let k_idx = ((b * num_heads + h) * seq_len + j) * head_dim + d;
                            dot += q[q_idx] * k[k_idx];
                        }
                        scores[j] = dot * scale;
                    }
                }

                // Softmax
                let max_score = scores.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                let mut exp_sum = 0.0f32;
                for j in 0..seq_len {
                    scores[j] = (scores[j] - max_score).exp();
                    exp_sum += scores[j];
                }
                for j in 0..seq_len {
                    scores[j] /= exp_sum;
                }

                // Weighted sum of values
                for d in 0..head_dim {
                    let mut sum = 0.0f32;
                    for j in 0..seq_len {
                        let v_idx = ((b * num_heads + h) * seq_len + j) * head_dim + d;
                        sum += scores[j] * v[v_idx];
                    }
                    let o_idx = ((b * num_heads + h) * seq_len + i) * head_dim + d;
                    output[o_idx] = sum;
                }
            }
        }
    }

    output
}

#[test]
#[ignore] // Requires ROCm
fn test_flash_attention_correctness() {
    let batch_size = 1;
    let num_heads = 2;
    let seq_len = 64;
    let head_dim = 32;

    // Generate random inputs
    let size = batch_size * num_heads * seq_len * head_dim;
    let q = generate_random_f32(size);
    let k = generate_random_f32(size);
    let v = generate_random_f32(size);

    // CPU reference
    let cpu_output =
        flash_attention_cpu(&q, &k, &v, batch_size, num_heads, seq_len, head_dim, true);

    // ROCm
    let ctx = HipContext::new(1).unwrap();
    let stream = ctx.get_stream();

    let d_q = copy_to_device(&q);
    let d_k = copy_to_device(&k);
    let d_v = copy_to_device(&v);
    let mut d_o = HipDeviceMemory::allocate(size * 4).unwrap();

    let scale = 1.0 / (head_dim as f32).sqrt();
    unsafe {
        ffi::launch_flash_attention_fp32(
            d_q.as_ptr() as *const f32,
            d_k.as_ptr() as *const f32,
            d_v.as_ptr() as *const f32,
            d_o.as_ptr() as *mut f32,
            batch_size as i32,
            num_heads as i32,
            seq_len as i32,
            head_dim as i32,
            scale,
            true,
            stream.as_ptr(),
        );
    }
    stream.synchronize().unwrap();

    let rocm_output = copy_from_device(&d_o, size);

    // Compare
    for i in 0..size {
        assert_relative_eq!(
            cpu_output[i],
            rocm_output[i],
            epsilon = EPSILON,
            max_relative = EPSILON,
        );
    }

    println!("✓ Flash Attention correctness test passed");
}

// ============================================================================
// RMSNorm Correctness
// ============================================================================

fn rmsnorm_cpu(input: &[f32], weight: &[f32], m: usize, n: usize, eps: f32) -> Vec<f32> {
    let mut output = vec![0.0f32; m * n];

    for i in 0..m {
        // Compute RMS
        let mut sum_sq = 0.0f32;
        for j in 0..n {
            let val = input[i * n + j];
            sum_sq += val * val;
        }
        let rms = (sum_sq / n as f32 + eps).sqrt();

        // Normalize and scale
        for j in 0..n {
            output[i * n + j] = (input[i * n + j] / rms) * weight[j];
        }
    }

    output
}

#[test]
#[ignore]
fn test_rmsnorm_correctness() {
    let m = 8;
    let n = 512;
    let eps = 1e-5;

    let input = generate_random_f32(m * n);
    let weight = generate_random_f32(n);

    // CPU reference
    let cpu_output = rmsnorm_cpu(&input, &weight, m, n, eps);

    // ROCm
    let ctx = HipContext::new(1).unwrap();
    let stream = ctx.get_stream();

    let d_input = copy_to_device(&input);
    let d_weight = copy_to_device(&weight);
    let mut d_output = HipDeviceMemory::allocate(m * n * 4).unwrap();

    unsafe {
        ffi::launch_rmsnorm_fp32(
            d_input.as_ptr() as *const f32,
            d_weight.as_ptr() as *const f32,
            d_output.as_ptr() as *mut f32,
            m as i32,
            n as i32,
            eps,
            stream.as_ptr(),
        );
    }
    stream.synchronize().unwrap();

    let rocm_output = copy_from_device(&d_output, m * n);

    // Compare
    for i in 0..(m * n) {
        assert_relative_eq!(
            cpu_output[i],
            rocm_output[i],
            epsilon = EPSILON,
            max_relative = EPSILON,
        );
    }

    println!("✓ RMSNorm correctness test passed");
}

// ============================================================================
// RoPE Correctness
// ============================================================================

fn rope_cpu(
    input: &[f32],
    cos_cache: &[f32],
    sin_cache: &[f32],
    batch_size: usize,
    seq_len: usize,
    num_heads: usize,
    head_dim: usize,
) -> Vec<f32> {
    let mut output = vec![0.0f32; batch_size * seq_len * num_heads * head_dim];

    for b in 0..batch_size {
        for pos in 0..seq_len {
            for h in 0..num_heads {
                for pair_idx in 0..(head_dim / 2) {
                    let cos_val = cos_cache[pos * (head_dim / 2) + pair_idx];
                    let sin_val = sin_cache[pos * (head_dim / 2) + pair_idx];

                    let base_idx = ((b * seq_len + pos) * num_heads + h) * head_dim;
                    let idx0 = base_idx + pair_idx * 2;
                    let idx1 = base_idx + pair_idx * 2 + 1;

                    let x0 = input[idx0];
                    let x1 = input[idx1];

                    output[idx0] = x0 * cos_val - x1 * sin_val;
                    output[idx1] = x0 * sin_val + x1 * cos_val;
                }
            }
        }
    }

    output
}

#[test]
#[ignore]
fn test_rope_correctness() {
    let batch_size = 2;
    let seq_len = 128;
    let num_heads = 8;
    let head_dim = 64;

    let input = generate_random_f32(batch_size * seq_len * num_heads * head_dim);
    let cos_cache = generate_random_f32(seq_len * (head_dim / 2));
    let sin_cache = generate_random_f32(seq_len * (head_dim / 2));

    // CPU reference
    let cpu_output = rope_cpu(
        &input, &cos_cache, &sin_cache, batch_size, seq_len, num_heads, head_dim,
    );

    // ROCm
    let ctx = HipContext::new(1).unwrap();
    let stream = ctx.get_stream();

    let d_input = copy_to_device(&input);
    let d_cos = copy_to_device(&cos_cache);
    let d_sin = copy_to_device(&sin_cache);
    let mut d_output = HipDeviceMemory::allocate(input.len() * 4).unwrap();

    unsafe {
        ffi::launch_rope_forward_fp32(
            d_input.as_ptr() as *const f32,
            d_output.as_ptr() as *mut f32,
            d_cos.as_ptr() as *const f32,
            d_sin.as_ptr() as *const f32,
            batch_size as i32,
            seq_len as i32,
            num_heads as i32,
            head_dim as i32,
            stream.as_ptr(),
        );
    }
    stream.synchronize().unwrap();

    let rocm_output = copy_from_device(&d_output, input.len());

    // Compare
    for i in 0..input.len() {
        assert_relative_eq!(
            cpu_output[i],
            rocm_output[i],
            epsilon = EPSILON,
            max_relative = EPSILON,
        );
    }

    println!("✓ RoPE correctness test passed");
}

// ============================================================================
// INT8 GEMM Correctness (Basic)
// ============================================================================

#[test]
#[ignore]
fn test_int8_gemm_basic() {
    let m = 4;
    let n = 16;
    let k = 16;
    let group_size = 16;

    // Simple test data
    let a = vec![1.0f32; m * k];
    let w = vec![1i8; n * k];
    let scales = vec![1.0f32; n * (k / group_size)];

    let ctx = HipContext::new(1).unwrap();
    let stream = ctx.get_stream();

    let d_a = copy_to_device(&a);
    let mut d_w = HipDeviceMemory::allocate(n * k).unwrap();
    d_w.copy_from_host(bytemuck::cast_slice(&w)).unwrap();
    let d_scales = copy_to_device(&scales);
    let mut d_c = HipDeviceMemory::allocate(m * n * 4).unwrap();

    unsafe {
        ffi::launch_int8_gemm_fp32(
            d_a.as_ptr() as *const f32,
            d_w.as_ptr() as *const i8,
            d_scales.as_ptr() as *const f32,
            std::ptr::null(),
            std::ptr::null(),
            d_c.as_ptr() as *mut f32,
            m as i32,
            n as i32,
            k as i32,
            group_size as i32,
            false,
            stream.as_ptr(),
        );
    }
    stream.synchronize().unwrap();

    let result = copy_from_device(&d_c, m * n);

    // Expected: each output should be k (sum of k ones times scale of 1)
    for i in 0..(m * n) {
        assert_relative_eq!(result[i], k as f32, epsilon = EPSILON);
    }

    println!("✓ INT8 GEMM basic correctness test passed");
}
