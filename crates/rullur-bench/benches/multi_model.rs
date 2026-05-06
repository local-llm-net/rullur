//! Multi-model benchmark binary
//!
//! Run with: cargo bench --package rullur-bench --bench multi_model

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion};
use rullur_bench::{BenchmarkConfig, BenchmarkSuite};

fn benchmark_multi_model(c: &mut Criterion) {
    let suite = BenchmarkSuite::new();

    let mut group = c.benchmark_group("multi_model");

    let config = BenchmarkConfig {
        warmup_iterations: 3,
        iterations: 10,
        input_length: 128,
        output_length: 32,
        batch_size: 1,
        backend: "cpu".to_string(),
    };

    // Test with increasing number of models
    for num_models in [2, 4, 8] {
        group.bench_with_input(
            BenchmarkId::new("concurrent", num_models),
            &(config.clone(), num_models),
            |b, (cfg, n)| {
                b.iter(|| {
                    let result = suite
                        .multi_model
                        .benchmark_n_models(black_box(cfg), black_box(*n));
                    black_box(result)
                });
            },
        );
    }

    // Model switching overhead
    group.bench_function("switching_overhead", |b| {
        b.iter(|| {
            let result = suite
                .multi_model
                .benchmark_switching_overhead(black_box(&config));
            black_box(result)
        });
    });

    // Memory sharing
    for num_models in [2, 4, 8] {
        group.bench_with_input(
            BenchmarkId::new("memory_sharing", num_models),
            &(config.clone(), num_models),
            |b, (cfg, n)| {
                b.iter(|| {
                    let result = suite
                        .multi_model
                        .benchmark_memory_sharing(black_box(cfg), black_box(*n));
                    black_box(result)
                });
            },
        );
    }

    group.finish();
}

criterion_group!(benches, benchmark_multi_model);
criterion_main!(benches);
