//! Quick allocator performance demonstration
//!
//! This demonstrates the impact of different allocators on memory-intensive operations.
//!
//! Run with:
//!   cargo run --release --example allocator_demo
//!   cargo run --release --example allocator_demo --features mimalloc
//!   cargo run --release --example allocator_demo --features jemalloc

use std::time::Instant;

// Print allocator info
fn print_allocator() {
    #[cfg(feature = "mimalloc")]
    println!("🚀 Using: mimalloc");

    #[cfg(feature = "jemalloc")]
    println!("🚀 Using: jemalloc");

    #[cfg(not(any(feature = "mimalloc", feature = "jemalloc")))]
    println!("📦 Using: system allocator");
}

// Simulate model loading with many large allocations
fn simulate_model_loading(num_weights: usize, weight_size_kb: usize) -> std::time::Duration {
    let start = Instant::now();

    let bytes_per_weight = weight_size_kb * 1024;
    let mut weights = Vec::with_capacity(num_weights);

    for _ in 0..num_weights {
        let weight = vec![0u8; bytes_per_weight];
        weights.push(weight);
    }

    // Prevent optimization
    std::hint::black_box(weights);

    start.elapsed()
}

// Simulate many small allocations (like tensor operations)
fn simulate_tensor_ops(num_ops: usize) -> std::time::Duration {
    let start = Instant::now();

    let mut tensors = Vec::new();
    for _ in 0..num_ops {
        tensors.push(vec![0f32; 4096]);  // Small tensor
        tensors.push(vec![0f32; 16384]); // Medium tensor
        tensors.push(vec![0f32; 65536]); // Large tensor
    }

    std::hint::black_box(tensors);
    start.elapsed()
}

// Simulate concurrent allocations
fn simulate_concurrent(num_threads: usize, allocs_per_thread: usize) -> std::time::Duration {
    use std::thread;

    let start = Instant::now();

    let handles: Vec<_> = (0..num_threads)
        .map(|_| {
            thread::spawn(move || {
                let mut buffers = Vec::new();
                for _ in 0..allocs_per_thread {
                    buffers.push(vec![0u8; 1024 * 1024]); // 1MB allocations
                }
                std::hint::black_box(buffers);
            })
        })
        .collect();

    for handle in handles {
        handle.join().unwrap();
    }

    start.elapsed()
}

fn main() {
    println!("{}", "=".repeat(60));
    println!("Rullur Allocator Performance Demo");
    println!("{}", "=".repeat(60));

    print_allocator();
    println!();

    // Test 1: Model Loading Simulation
    println!("📋 Test 1: Model Loading (200 weights × 512KB each)");
    let duration = simulate_model_loading(200, 512);
    println!("   Time: {:.2}ms", duration.as_secs_f64() * 1000.0);
    println!();

    // Test 2: Tensor Operations
    println!("📋 Test 2: Tensor Operations (100 iterations)");
    let duration = simulate_tensor_ops(100);
    println!("   Time: {:.2}ms", duration.as_secs_f64() * 1000.0);
    println!();

    // Test 3: Concurrent Allocations
    println!("📋 Test 3: Concurrent Allocations (4 threads × 50 allocs)");
    let duration = simulate_concurrent(4, 50);
    println!("   Time: {:.2}ms", duration.as_secs_f64() * 1000.0);
    println!();

    println!("{}", "=".repeat(60));
    println!("✅ Demo Complete!");
    println!("{}", "=".repeat(60));
    println!("\nTo compare allocators, run:");
    println!("  cargo run --release --example allocator_demo                        # jemalloc (default)");
    println!("  cargo run --release --example allocator_demo --no-default-features  # system");
    println!("  cargo run --release --example allocator_demo --features mimalloc    # mimalloc");
}
