//! Single-model benchmark binary
//!
//! Run with: cargo bench --package rullur-bench --bench single_model

use criterion::{black_box, criterion_group, criterion_main, Criterion, BenchmarkId};
use rullur_bench::{BenchmarkConfig, BenchmarkSuite};

fn benchmark_single_model(c: &mut Criterion) {
    let suite = BenchmarkSuite::new();

    let mut group = c.benchmark_group("single_model");

    // Test different input lengths
    for input_len in [128, 512, 2048] {
        let config = BenchmarkConfig {
            warmup_iterations: 3,
            iterations: 10,
            input_length: input_len,
            output_length: 32,
            batch_size: 1,
            backend: "cpu".to_string(),
        };

        group.bench_with_input(
            BenchmarkId::new("prefill", input_len),
            &config,
            |b, cfg| {
                b.iter(|| {
                    let result = suite.single_model.benchmark_prefill(black_box(cfg));
                    black_box(result)
                });
            },
        );
    }

    // Test different output lengths
    for output_len in [32, 128, 512] {
        let config = BenchmarkConfig {
            warmup_iterations: 3,
            iterations: 10,
            input_length: 128,
            output_length: output_len,
            batch_size: 1,
            backend: "cpu".to_string(),
        };

        group.bench_with_input(
            BenchmarkId::new("decode", output_len),
            &config,
            |b, cfg| {
                b.iter(|| {
                    let result = suite.single_model.benchmark_decode(black_box(cfg));
                    black_box(result)
                });
            },
        );
    }

    // Test different batch sizes
    for batch_size in [1, 4, 8] {
        let config = BenchmarkConfig {
            warmup_iterations: 3,
            iterations: 10,
            input_length: 128,
            output_length: 32,
            batch_size,
            backend: "cpu".to_string(),
        };

        group.bench_with_input(
            BenchmarkId::new("batch", batch_size),
            &config,
            |b, cfg| {
                b.iter(|| {
                    let result = suite.single_model.benchmark_end_to_end(black_box(cfg));
                    black_box(result)
                });
            },
        );
    }

    group.finish();
}

criterion_group!(benches, benchmark_single_model);
criterion_main!(benches);
