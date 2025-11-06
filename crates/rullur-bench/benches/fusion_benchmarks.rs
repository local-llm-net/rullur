//! Kernel fusion benchmarks
//!
//! Measures performance improvements from fusing operations:
//! - RmsNorm + GEMM (expected 1.7x speedup)
//! - GEMM + GEMM
//! - Elementwise operations
//! - Attention patterns
//!
//! Run with: cargo bench --package rullur-bench --bench fusion_benchmarks

use criterion::{black_box, criterion_group, criterion_main, Criterion, BenchmarkId};
use rullur_cpu::ops;
use ndarray::{Array2, ArrayViewMut2};
use rand::Rng;

/// Simple matmul wrapper around GEMM
fn matmul_f32(a: &Array2<f32>, b: &Array2<f32>) -> Array2<f32> {
    let m = a.nrows();
    let n = b.ncols();
    let mut c = Array2::zeros((m, n));
    ops::gemm_f32(a.view(), b.view(), c.view_mut(), 1.0, 0.0, false, false).unwrap();
    c
}

/// Benchmark RmsNorm + GEMM fusion
fn benchmark_rmsnorm_gemm_fusion(c: &mut Criterion) {
    let mut group = c.benchmark_group("rmsnorm_gemm_fusion");

    // Test different sizes
    for size in [512, 1024, 4096] {
        // Create test data
        let input = create_random_array(1, size);
        let weight = create_random_array(size, size);
        let eps = 1e-5;

        // Unfused: RmsNorm then GEMM
        group.bench_with_input(
            BenchmarkId::new("unfused", format!("1x{}x{}", size, size)),
            &size,
            |bencher, _| {
                bencher.iter(|| {
                    let normalized = ops::rms_norm_f32(
                        black_box(input.view()),
                        black_box(eps),
                    );
                    let output = matmul_f32(
                        black_box(&normalized),
                        black_box(&weight),
                    );
                    black_box(output)
                });
            },
        );

        // TODO: Fused version (when implemented)
        // Expected 1.7x speedup based on research
        /*
        group.bench_with_input(
            BenchmarkId::new("fused", format!("1x{}x{}", size, size)),
            &size,
            |b, _| {
                b.iter(|| {
                    let output = ops::fused_rmsnorm_gemm_f32(
                        black_box(input.view()),
                        black_box(weight.view()),
                        black_box(eps),
                    ).unwrap();
                    black_box(output)
                });
            },
        );
        */
    }

    group.finish();
}

/// Benchmark attention pattern fusions
fn benchmark_attention_fusion(c: &mut Criterion) {
    let mut group = c.benchmark_group("attention_fusion");

    let seq_len = 128;
    let hidden = 512;

    let q = create_random_array(seq_len, hidden);
    let k = create_random_array(seq_len, hidden);
    let v = create_random_array(seq_len, hidden);

    // Unfused attention
    group.bench_function("unfused", |bencher| {
        bencher.iter(|| {
            let output = ops::attention_f32(
                black_box(q.view()),
                black_box(k.view()),
                black_box(v.view()),
                black_box(true),
            );
            black_box(output)
        });
    });

    // TODO: Flash attention (when implemented)
    /*
    group.bench_function("flash", |b| {
        b.iter(|| {
            let output = ops::flash_attention_f32(
                black_box(q.view()),
                black_box(k.view()),
                black_box(v.view()),
                black_box(true),
            ).unwrap();
            black_box(output)
        });
    });
    */

    group.finish();
}

/// Benchmark elementwise operation fusion
fn benchmark_elementwise_fusion(c: &mut Criterion) {
    let mut group = c.benchmark_group("elementwise_fusion");

    let size = 4096;
    let a_arr = create_random_array(1, size);
    let b_arr = create_random_array(1, size);
    let c_arr = create_random_array(1, size);

    use rullur_micro_ops::BinaryOp;

    // Unfused: separate Add and Mul
    group.bench_function("unfused_add_mul", |bencher| {
        bencher.iter(|| {
            let temp = ops::elementwise_binary_f32(
                black_box(a_arr.view()),
                black_box(b_arr.view()),
                black_box(BinaryOp::Add),
            ).unwrap();
            let output = ops::elementwise_binary_f32(
                black_box(temp.view()),
                black_box(c_arr.view()),
                black_box(BinaryOp::Mul),
            ).unwrap();
            black_box(output)
        });
    });

    // TODO: Fused version (when implemented)
    // Expected 2x speedup for simple elementwise chains
    /*
    group.bench_function("fused_add_mul", |b| {
        b.iter(|| {
            let output = ops::fused_add_mul_f32(
                black_box(a.view()),
                black_box(b.view()),
                black_box(c_arr.view()),
            ).unwrap();
            black_box(output)
        });
    });
    */

    group.finish();
}

/// Benchmark memory overhead vs compute time
fn benchmark_memory_overhead(c: &mut Criterion) {
    let mut group = c.benchmark_group("memory_overhead");

    // Small operations (memory bound)
    group.bench_function("small_matmul_64x64", |bencher| {
        let a = create_random_array(64, 64);
        let weight = create_random_array(64, 64);
        bencher.iter(|| {
            let output = matmul_f32(black_box(&a), black_box(&weight));
            black_box(output)
        });
    });

    // Medium operations
    group.bench_function("medium_matmul_512x512", |bencher| {
        let a = create_random_array(512, 512);
        let weight = create_random_array(512, 512);
        bencher.iter(|| {
            let output = matmul_f32(black_box(&a), black_box(&weight));
            black_box(output)
        });
    });

    // Large operations (compute bound)
    group.bench_function("large_matmul_2048x2048", |bencher| {
        let a = create_random_array(2048, 2048);
        let weight = create_random_array(2048, 2048);
        bencher.iter(|| {
            let output = matmul_f32(black_box(&a), black_box(&weight));
            black_box(output)
        });
    });

    group.finish();
}

// Helper function to create random arrays
fn create_random_array(rows: usize, cols: usize) -> Array2<f32> {
    let mut rng = rand::thread_rng();
    Array2::from_shape_fn((rows, cols), |_| rng.gen_range(-1.0..1.0))
}

criterion_group!(
    benches,
    benchmark_rmsnorm_gemm_fusion,
    benchmark_attention_fusion,
    benchmark_elementwise_fusion,
    benchmark_memory_overhead
);
criterion_main!(benches);
