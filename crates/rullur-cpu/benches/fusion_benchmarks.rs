use criterion::{black_box, criterion_group, criterion_main, Criterion, BenchmarkId};
use ndarray::Array2;
use rullur_cpu::fusion::rmsnorm_gemm_f32;
use rullur_cpu::simd::gemm::{rmsnorm_f32, gemm_f32};

/// Benchmark fused RMSNorm+GEMM vs unfused sequence
fn bench_rmsnorm_gemm_fusion(c: &mut Criterion) {
    let mut group = c.benchmark_group("rmsnorm_gemm_fusion");

    // Test different sizes (using smaller dimensions for benchmark speed)
    // Format: (batch, in_features, out_features)
    let sizes = [
        (1, 512, 512),        // Small single token
        (16, 512, 512),       // Small batch
        (32, 512, 2048),      // Expansion
        (8, 1024, 1024),      // Medium size
    ];

    for (batch, in_feat, out_feat) in sizes.iter() {
        let label = format!("{}x{}x{}", batch, in_feat, out_feat);

        let x = Array2::from_shape_fn((*batch, *in_feat), |(i, j)| {
            ((i + j) as f32) / 1000.0
        });

        let weight = Array2::from_shape_fn((*in_feat, *out_feat), |(i, j)| {
            ((i as i32 - j as i32) as f32) / 10000.0
        });

        // Benchmark unfused version
        group.bench_with_input(
            BenchmarkId::new("unfused", &label),
            &label,
            |bencher, _| {
                bencher.iter(|| {
                    // Step 1: RMSNorm
                    let x_norm = rmsnorm_f32(black_box(x.view()), black_box(1e-6));

                    // Step 2: GEMM
                    let mut output = Array2::zeros((*batch, *out_feat));
                    gemm_f32(
                        black_box(x_norm.view()),
                        black_box(weight.view()),
                        black_box(output.view_mut()),
                        black_box(1.0),
                        black_box(0.0),
                    );
                    output
                });
            },
        );

        // Benchmark fused version
        group.bench_with_input(
            BenchmarkId::new("fused", &label),
            &label,
            |bencher, _| {
                bencher.iter(|| {
                    let mut output = Array2::zeros((*batch, *out_feat));
                    rmsnorm_gemm_f32(
                        black_box(x.view()),
                        black_box(weight.view()),
                        black_box(output.view_mut()),
                        black_box(1e-6),
                        black_box(1.0),
                        black_box(0.0),
                    );
                    output
                });
            },
        );
    }

    group.finish();
}

/// Benchmark memory allocation overhead in unfused version
fn bench_memory_overhead(c: &mut Criterion) {
    let mut group = c.benchmark_group("memory_overhead");

    let batch = 16;
    let features = 512;

    let x = Array2::from_shape_fn((batch, features), |(i, j)| {
        ((i + j) as f32) / 1000.0
    });

    // Benchmark just the RMSNorm + allocation
    group.bench_function("rmsnorm_with_alloc", |bencher| {
        bencher.iter(|| {
            rmsnorm_f32(black_box(x.view()), black_box(1e-6))
        });
    });

    // Benchmark fused (no intermediate allocation)
    let weight = Array2::zeros((features, features));
    group.bench_function("fused_no_intermediate", |bencher| {
        bencher.iter(|| {
            let mut output = Array2::zeros((batch, features));
            rmsnorm_gemm_f32(
                black_box(x.view()),
                black_box(weight.view()),
                black_box(output.view_mut()),
                black_box(1e-6),
                black_box(1.0),
                black_box(0.0),
            );
            output
        });
    });

    group.finish();
}

/// Benchmark cache behavior with different batch sizes
fn bench_cache_behavior(c: &mut Criterion) {
    let mut group = c.benchmark_group("cache_behavior");

    let in_feat = 512;
    let out_feat = 512;

    for batch in [1, 2, 4, 8, 16, 32].iter() {
        let label = format!("batch_{}", batch);

        let x = Array2::from_shape_fn((*batch, in_feat), |(i, j)| {
            ((i + j) as f32) / 1000.0
        });

        let weight = Array2::from_shape_fn((in_feat, out_feat), |(i, j)| {
            ((i as i32 - j as i32) as f32) / 10000.0
        });

        group.bench_with_input(
            BenchmarkId::new("fused", &label),
            &label,
            |bencher, _| {
                bencher.iter(|| {
                    let mut output = Array2::zeros((*batch, out_feat));
                    rmsnorm_gemm_f32(
                        black_box(x.view()),
                        black_box(weight.view()),
                        black_box(output.view_mut()),
                        black_box(1e-6),
                        black_box(1.0),
                        black_box(0.0),
                    );
                    output
                });
            },
        );
    }

    group.finish();
}

criterion_group!(
    benches,
    bench_rmsnorm_gemm_fusion,
    bench_memory_overhead,
    bench_cache_behavior
);
criterion_main!(benches);
