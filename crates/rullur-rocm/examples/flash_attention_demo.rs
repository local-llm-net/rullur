//! Flash Attention Demo
//!
//! Demonstrates Flash Attention on AMD GPU with performance comparison.
//!
//! Run with: cargo run --example flash_attention_demo --features rocm --release

use rullur_rocm::{ffi, HipContext, HipDeviceMemory};
use std::time::Instant;

fn main() {
    println!("=== Flash Attention Demo ===\n");

    // Configuration
    let batch_size = 1;
    let num_heads = 12;
    let seq_len = 512;
    let head_dim = 64;

    println!("Configuration:");
    println!("  Batch size: {}", batch_size);
    println!("  Num heads: {}", num_heads);
    println!("  Sequence length: {}", seq_len);
    println!("  Head dimension: {}", head_dim);
    println!();

    // Generate random input data
    println!("Generating random input data...");
    let size = batch_size * num_heads * seq_len * head_dim;
    let q: Vec<f32> = (0..size).map(|i| (i as f32 * 0.01).sin()).collect();
    let k: Vec<f32> = (0..size).map(|i| (i as f32 * 0.01).cos()).collect();
    let v: Vec<f32> = (0..size).map(|i| (i as f32 * 0.01).tan()).collect();

    println!(
        "Input size: {} elements ({} MB)",
        size,
        size * 4 / 1024 / 1024
    );
    println!();

    // Initialize HIP context
    println!("Initializing ROCm/HIP...");
    let ctx = HipContext::new(1).expect("Failed to create HIP context");
    let stream = ctx.get_stream();
    println!("✓ HIP context created");
    println!();

    // Allocate device memory
    println!("Allocating GPU memory...");
    let bytes = size * 4; // 4 bytes per f32
    let mut d_q = HipDeviceMemory::allocate(bytes).expect("Failed to allocate Q");
    let mut d_k = HipDeviceMemory::allocate(bytes).expect("Failed to allocate K");
    let mut d_v = HipDeviceMemory::allocate(bytes).expect("Failed to allocate V");
    let mut d_o = HipDeviceMemory::allocate(bytes).expect("Failed to allocate O");
    println!("✓ Allocated {} MB on GPU", (bytes * 4) / 1024 / 1024);
    println!();

    // Copy data to GPU
    println!("Copying data to GPU...");
    let copy_start = Instant::now();
    d_q.copy_from_host(bytemuck::cast_slice(&q))
        .expect("Failed to copy Q");
    d_k.copy_from_host(bytemuck::cast_slice(&k))
        .expect("Failed to copy K");
    d_v.copy_from_host(bytemuck::cast_slice(&v))
        .expect("Failed to copy V");
    let copy_time = copy_start.elapsed();
    println!(
        "✓ Data copied in {:.2}ms ({:.2} GB/s)",
        copy_time.as_secs_f64() * 1000.0,
        (bytes * 3) as f64 / 1e9 / copy_start.elapsed().as_secs_f64()
    );
    println!();

    // Warm-up run
    println!("Warming up GPU...");
    let scale = 1.0 / (head_dim as f32).sqrt();
    for _ in 0..3 {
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
                true, // causal
                stream.as_ptr(),
            );
        }
        stream.synchronize().unwrap();
    }
    println!("✓ Warm-up complete");
    println!();

    // Benchmark
    println!("Running Flash Attention benchmark (10 iterations)...");
    let num_iters = 10;
    let mut times = Vec::new();

    for i in 0..num_iters {
        let start = Instant::now();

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

        let elapsed = start.elapsed();
        times.push(elapsed);

        print!(
            "  Iteration {}: {:.2}ms\r",
            i + 1,
            elapsed.as_secs_f64() * 1000.0
        );
    }
    println!();
    println!();

    // Statistics
    let avg_time = times.iter().sum::<std::time::Duration>() / times.len() as u32;
    let min_time = times.iter().min().unwrap();
    let max_time = times.iter().max().unwrap();

    // Calculate FLOPS
    // Attention: O(n²d) ops per head, where n=seq_len, d=head_dim
    // Total: batch_size * num_heads * (2 * n² * d + n * d)
    let ops_per_head = 2.0 * (seq_len * seq_len * head_dim) as f64 + (seq_len * head_dim) as f64;
    let total_ops = (batch_size * num_heads) as f64 * ops_per_head;
    let gflops = (total_ops / 1e9) / avg_time.as_secs_f64();

    println!("Results:");
    println!("  Average time: {:.2}ms", avg_time.as_secs_f64() * 1000.0);
    println!("  Min time:     {:.2}ms", min_time.as_secs_f64() * 1000.0);
    println!("  Max time:     {:.2}ms", max_time.as_secs_f64() * 1000.0);
    println!("  Performance:  {:.2} GFLOPS", gflops);
    println!();

    // Copy result back
    println!("Copying result from GPU...");
    let mut output = vec![0.0f32; size];
    d_o.copy_to_host(bytemuck::cast_slice_mut(&mut output))
        .expect("Failed to copy result");
    println!("✓ Result copied");
    println!();

    // Verify result (basic sanity check)
    let nan_count = output.iter().filter(|x| x.is_nan()).count();
    let inf_count = output.iter().filter(|x| x.is_infinite()).count();
    let zero_count = output.iter().filter(|x| **x == 0.0).count();

    println!("Output validation:");
    println!("  NaN values: {}", nan_count);
    println!("  Inf values: {}", inf_count);
    println!("  Zero values: {}", zero_count);
    println!("  Sample values: {:?}", &output[0..5]);

    if nan_count == 0 && inf_count == 0 {
        println!("\n✓ Output looks valid!");
    } else {
        println!("\n⚠ Output may have issues");
    }

    println!("\n=== Demo Complete ===");
}
