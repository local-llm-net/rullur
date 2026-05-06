use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion};
use ndarray::Array2;
use rullur_cpu::simd::fallback::{gemm_f32_scalar, rmsnorm_f32_scalar};
use rullur_cpu::simd::{gemm::gemm_f32, gemm::rmsnorm_f32};

/// Benchmark GEMM at different matrix sizes
fn bench_gemm_sizes(c: &mut Criterion) {
    let mut group = c.benchmark_group("gemm_matrix_sizes");

    for size in [32, 64, 128, 256, 512, 1024].iter() {
        // Create test matrices
        let a = Array2::from_shape_fn((*size, *size), |(i, j)| (i + j) as f32 / 100.0);
        let b = Array2::from_shape_fn((*size, *size), |(i, j)| {
            (i as i32 - j as i32) as f32 / 100.0
        });

        // Benchmark SIMD version
        group.bench_with_input(BenchmarkId::new("simd", size), size, |bencher, _| {
            bencher.iter(|| {
                let mut c = Array2::zeros((*size, *size));
                gemm_f32(
                    black_box(a.view()),
                    black_box(b.view()),
                    black_box(c.view_mut()),
                    black_box(1.0),
                    black_box(0.0),
                );
                c
            });
        });

        // Benchmark scalar version for comparison
        group.bench_with_input(BenchmarkId::new("scalar", size), size, |bencher, _| {
            bencher.iter(|| {
                let mut c = Array2::zeros((*size, *size));
                gemm_f32_scalar(
                    black_box(a.view()),
                    black_box(b.view()),
                    black_box(c.view_mut()),
                    black_box(1.0),
                    black_box(0.0),
                );
                c
            });
        });
    }

    group.finish();
}

/// Benchmark GEMM with different alpha/beta values
fn bench_gemm_alpha_beta(c: &mut Criterion) {
    let mut group = c.benchmark_group("gemm_alpha_beta");
    let size = 256;

    let a = Array2::from_shape_fn((size, size), |(i, j)| (i + j) as f32 / 100.0);
    let b = Array2::from_shape_fn((size, size), |(i, j)| (i as i32 - j as i32) as f32 / 100.0);

    // Test different combinations
    for (alpha, beta) in [(1.0, 0.0), (1.0, 1.0), (0.5, 0.5), (2.0, 0.0)].iter() {
        let label = format!("alpha_{}_beta_{}", alpha, beta);

        group.bench_with_input(BenchmarkId::new("simd", &label), &label, |bencher, _| {
            bencher.iter(|| {
                let mut c = Array2::ones((size, size));
                gemm_f32(
                    black_box(a.view()),
                    black_box(b.view()),
                    black_box(c.view_mut()),
                    black_box(*alpha),
                    black_box(*beta),
                );
                c
            });
        });
    }

    group.finish();
}

/// Benchmark RMSNorm at different sizes
fn bench_rmsnorm_sizes(c: &mut Criterion) {
    let mut group = c.benchmark_group("rmsnorm_sizes");

    // Test different (batch, features) combinations
    for (batch, features) in [(1, 4096), (4, 4096), (16, 4096), (32, 2048), (64, 1024)].iter() {
        let size_label = format!("{}x{}", batch, features);
        let x = Array2::from_shape_fn((*batch, *features), |(i, j)| (i + j) as f32 / 100.0);

        // Benchmark SIMD version
        group.bench_with_input(
            BenchmarkId::new("simd", &size_label),
            &size_label,
            |bencher, _| {
                bencher.iter(|| rmsnorm_f32(black_box(x.view()), black_box(1e-6)));
            },
        );

        // Benchmark scalar version
        group.bench_with_input(
            BenchmarkId::new("scalar", &size_label),
            &size_label,
            |bencher, _| {
                bencher.iter(|| rmsnorm_f32_scalar(black_box(x.view()), black_box(1e-6)));
            },
        );
    }

    group.finish();
}

/// Benchmark typical LLM workload patterns
fn bench_llm_workload(c: &mut Criterion) {
    let mut group = c.benchmark_group("llm_workload");

    // Typical attention head computation: (batch * seq_len, d_model) @ (d_model, d_model)
    // Common sizes: d_model = 4096, batch * seq_len varies

    let d_model = 4096;

    for batch_seq in [1, 8, 32, 128].iter() {
        let label = format!("batch_seq_{}", batch_seq);

        let a = Array2::from_shape_fn((*batch_seq, d_model), |(i, j)| (i + j) as f32 / 1000.0);
        let b = Array2::from_shape_fn((d_model, d_model), |(i, j)| {
            (i as i32 - j as i32) as f32 / 1000.0
        });

        group.bench_with_input(
            BenchmarkId::new("gemm_simd", &label),
            &label,
            |bencher, _| {
                bencher.iter(|| {
                    let mut c = Array2::zeros((*batch_seq, d_model));
                    gemm_f32(
                        black_box(a.view()),
                        black_box(b.view()),
                        black_box(c.view_mut()),
                        black_box(1.0),
                        black_box(0.0),
                    );
                    c
                });
            },
        );

        // Also benchmark RMSNorm for typical layer norm operations
        group.bench_with_input(
            BenchmarkId::new("rmsnorm_simd", &label),
            &label,
            |bencher, _| {
                bencher.iter(|| rmsnorm_f32(black_box(a.view()), black_box(1e-6)));
            },
        );
    }

    group.finish();
}

/// Benchmark non-square matrices (common in LLM feed-forward layers)
fn bench_gemm_non_square(c: &mut Criterion) {
    let mut group = c.benchmark_group("gemm_non_square");

    // Typical shapes: (batch, d_model) @ (d_model, 4 * d_model) for FFN expansion
    let shapes = [
        (32, 4096, 16384), // Batch 32, expand 4x
        (64, 2048, 8192),  // Batch 64, expand 4x
        (128, 1024, 4096), // Batch 128, expand 4x
    ];

    for (m, k, n) in shapes.iter() {
        let label = format!("{}x{}x{}", m, k, n);

        let a = Array2::from_shape_fn((*m, *k), |(i, j)| (i + j) as f32 / 1000.0);
        let b = Array2::from_shape_fn((*k, *n), |(i, j)| (i as i32 - j as i32) as f32 / 1000.0);

        group.bench_with_input(BenchmarkId::new("simd", &label), &label, |bencher, _| {
            bencher.iter(|| {
                let mut c = Array2::zeros((*m, *n));
                gemm_f32(
                    black_box(a.view()),
                    black_box(b.view()),
                    black_box(c.view_mut()),
                    black_box(1.0),
                    black_box(0.0),
                );
                c
            });
        });

        group.bench_with_input(BenchmarkId::new("scalar", &label), &label, |bencher, _| {
            bencher.iter(|| {
                let mut c = Array2::zeros((*m, *n));
                gemm_f32_scalar(
                    black_box(a.view()),
                    black_box(b.view()),
                    black_box(c.view_mut()),
                    black_box(1.0),
                    black_box(0.0),
                );
                c
            });
        });
    }

    group.finish();
}

criterion_group!(
    benches,
    bench_gemm_sizes,
    bench_gemm_alpha_beta,
    bench_rmsnorm_sizes,
    bench_llm_workload,
    bench_gemm_non_square
);
criterion_main!(benches);
