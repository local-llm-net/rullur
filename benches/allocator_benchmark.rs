//! Benchmark comparing different memory allocators
//!
//! This benchmark measures the impact of mimalloc vs jemalloc vs system allocator
//! on memory-intensive operations like model loading and tensor allocations.
//!
//! Run with:
//!   cargo bench --bench allocator_benchmark
//!   cargo bench --bench allocator_benchmark --features mimalloc
//!   cargo bench --bench allocator_benchmark --features jemalloc

use criterion::{black_box, criterion_group, criterion_main, Criterion, BenchmarkId};
use rullur_core::{DataType, TensorShape};
use rullur_cpu::CpuBackend;
use rullur_core::Backend;
use std::sync::Arc;

/// Simulate model loading with many allocations
fn simulate_model_loading(num_weights: usize, weight_size_kb: usize) {
    let bytes_per_weight = weight_size_kb * 1024;
    let mut weights = Vec::with_capacity(num_weights);

    for _ in 0..num_weights {
        let weight = vec![0u8; bytes_per_weight];
        weights.push(weight);
    }

    // Prevent optimization
    black_box(weights);
}

/// Simulate tensor allocations during inference
fn simulate_tensor_operations(backend: &Arc<dyn Backend>, num_ops: usize) {
    let shapes = vec![
        TensorShape::new(vec![1, 512, 4096], DataType::F32),   // Attention
        TensorShape::new(vec![1, 512, 11008], DataType::F32),  // FFN
        TensorShape::new(vec![4096, 4096], DataType::F32),     // Weight matrix
    ];

    for _ in 0..num_ops {
        for shape in &shapes {
            let buffer = backend.allocate_buffer(shape).unwrap();
            // Immediately free to stress the allocator
            backend.free_buffer(buffer).unwrap();
        }
    }
}

/// Benchmark concurrent allocations
fn simulate_concurrent_allocations(num_threads: usize, allocations_per_thread: usize) {
    use std::thread;

    let handles: Vec<_> = (0..num_threads)
        .map(|_| {
            thread::spawn(move || {
                let mut buffers = Vec::new();
                for _ in 0..allocations_per_thread {
                    let buf = vec![0u8; 1024 * 1024]; // 1MB allocations
                    buffers.push(buf);
                }
                black_box(buffers);
            })
        })
        .collect();

    for handle in handles {
        handle.join().unwrap();
    }
}

fn bench_model_loading(c: &mut Criterion) {
    let mut group = c.benchmark_group("model_loading");
    group.sample_size(10);  // Reduce sample size for faster benchmarks

    // Simulate different model sizes (using smaller sizes for faster benchmarks)
    let configs = vec![
        ("Small-Model", 100, 512),     // 100 weights × 512KB each
        ("Medium-Model", 200, 1024),   // 200 weights × 1MB each
    ];

    for (name, num_weights, weight_size_kb) in configs {
        group.bench_with_input(
            BenchmarkId::from_parameter(name),
            &(num_weights, weight_size_kb),
            |b, &(nw, ws)| {
                b.iter(|| simulate_model_loading(nw, ws))
            },
        );
    }

    group.finish();
}

fn bench_tensor_operations(c: &mut Criterion) {
    let mut group = c.benchmark_group("tensor_operations");
    group.sample_size(10);
    let backend: Arc<dyn Backend> = Arc::new(CpuBackend::new());

    for num_ops in [10, 25, 50] {
        group.bench_with_input(
            BenchmarkId::from_parameter(num_ops),
            &num_ops,
            |b, &ops| {
                b.iter(|| simulate_tensor_operations(&backend, ops))
            },
        );
    }

    group.finish();
}

fn bench_concurrent_allocations(c: &mut Criterion) {
    let mut group = c.benchmark_group("concurrent_allocations");
    group.sample_size(10);

    let configs = vec![
        (2, 50),   // 2 threads × 50 allocations
        (4, 50),   // 4 threads × 50 allocations
    ];

    for (threads, allocs) in configs {
        group.bench_with_input(
            BenchmarkId::new("threads", threads),
            &(threads, allocs),
            |b, &(t, a)| {
                b.iter(|| simulate_concurrent_allocations(t, a))
            },
        );
    }

    group.finish();
}

fn bench_memory_fragmentation(c: &mut Criterion) {
    let mut group = c.benchmark_group("memory_fragmentation");
    group.sample_size(10);

    group.bench_function("mixed_sizes", |b| {
        b.iter(|| {
            let mut buffers = Vec::new();

            // Allocate various sizes
            for _ in 0..50 {
                buffers.push(vec![0u8; 1024]);        // 1KB
                buffers.push(vec![0u8; 256 * 1024]);  // 256KB
                buffers.push(vec![0u8; 128]);         // 128B
            }

            // Free half in random order
            for i in (0..buffers.len()).step_by(2) {
                buffers.swap_remove(i % buffers.len());
            }

            // Allocate again
            for _ in 0..25 {
                buffers.push(vec![0u8; 128 * 1024]); // 128KB
            }

            black_box(buffers);
        })
    });

    group.finish();
}

criterion_group!(
    benches,
    bench_model_loading,
    bench_tensor_operations,
    bench_concurrent_allocations,
    bench_memory_fragmentation
);

criterion_main!(benches);
