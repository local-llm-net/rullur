use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion};
use ndarray::Array2;
use rullur_cpu::flash_attention_simple::{flash_attention_forward, FlashAttentionConfig};

/// Standard attention (for comparison)
fn standard_attention(
    query: &Array2<f32>,
    key: &Array2<f32>,
    value: &Array2<f32>,
    scale: f32,
) -> Array2<f32> {
    let scores = query.dot(&key.t()) * scale;

    // Softmax over last dimension
    let mut attention = Array2::zeros(scores.raw_dim());
    for (i, (score_row, mut attn_row)) in scores
        .rows()
        .into_iter()
        .zip(attention.rows_mut())
        .enumerate()
    {
        // Find max for numerical stability
        let max_score = score_row.iter().copied().fold(f32::NEG_INFINITY, f32::max);

        // Compute exp and sum
        let mut sum = 0.0f32;
        for (j, &score) in score_row.iter().enumerate() {
            let exp_val = (score - max_score).exp();
            attn_row[j] = exp_val;
            sum += exp_val;
        }

        // Normalize
        for val in attn_row.iter_mut() {
            *val /= sum;
        }
    }

    attention.dot(value)
}

fn bench_flash_attention_vs_standard(c: &mut Criterion) {
    let mut group = c.benchmark_group("attention_comparison");

    for seq_len in [128, 256, 512, 1024].iter() {
        let head_dim = 64;

        let query =
            Array2::from_shape_fn((*seq_len, head_dim), |(i, j)| ((i + j) as f32).sin() * 0.1);
        let key = Array2::from_shape_fn((*seq_len, head_dim), |(i, j)| {
            ((i * 2 + j) as f32).cos() * 0.1
        });
        let value = Array2::from_shape_fn((*seq_len, head_dim), |(i, j)| {
            ((i + j * 2) as f32).sin() * 0.1
        });

        let scale = 1.0 / (head_dim as f32).sqrt();

        // Benchmark standard attention
        group.bench_with_input(BenchmarkId::new("standard", seq_len), seq_len, |b, _| {
            b.iter(|| {
                black_box(standard_attention(
                    black_box(&query),
                    black_box(&key),
                    black_box(&value),
                    black_box(scale),
                ))
            })
        });

        // Benchmark Flash Attention
        let config = FlashAttentionConfig {
            block_size: 64,
            causal: false,
            scale,
        };

        group.bench_with_input(BenchmarkId::new("flash", seq_len), seq_len, |b, _| {
            b.iter(|| {
                black_box(
                    flash_attention_forward(
                        black_box(&query),
                        black_box(&key),
                        black_box(&value),
                        black_box(config),
                    )
                    .unwrap(),
                )
            })
        });
    }

    group.finish();
}

fn bench_flash_attention_block_sizes(c: &mut Criterion) {
    let mut group = c.benchmark_group("flash_attention_block_sizes");

    let seq_len = 512;
    let head_dim = 64;

    let query = Array2::from_shape_fn((seq_len, head_dim), |(i, j)| ((i + j) as f32).sin() * 0.1);
    let key = Array2::from_shape_fn((seq_len, head_dim), |(i, j)| {
        ((i * 2 + j) as f32).cos() * 0.1
    });
    let value = Array2::from_shape_fn((seq_len, head_dim), |(i, j)| {
        ((i + j * 2) as f32).sin() * 0.1
    });

    let scale = 1.0 / (head_dim as f32).sqrt();

    for block_size in [32, 64, 128, 256].iter() {
        let config = FlashAttentionConfig {
            block_size: *block_size,
            causal: false,
            scale,
        };

        group.bench_with_input(
            BenchmarkId::new("block_size", block_size),
            block_size,
            |b, _| {
                b.iter(|| {
                    black_box(
                        flash_attention_forward(
                            black_box(&query),
                            black_box(&key),
                            black_box(&value),
                            black_box(config),
                        )
                        .unwrap(),
                    )
                })
            },
        );
    }

    group.finish();
}

fn bench_causal_vs_non_causal(c: &mut Criterion) {
    let mut group = c.benchmark_group("causal_attention");

    let seq_len = 512;
    let head_dim = 64;

    let query = Array2::from_shape_fn((seq_len, head_dim), |(i, j)| ((i + j) as f32).sin() * 0.1);
    let key = Array2::from_shape_fn((seq_len, head_dim), |(i, j)| {
        ((i * 2 + j) as f32).cos() * 0.1
    });
    let value = Array2::from_shape_fn((seq_len, head_dim), |(i, j)| {
        ((i + j * 2) as f32).sin() * 0.1
    });

    let scale = 1.0 / (head_dim as f32).sqrt();

    // Non-causal
    let config_non_causal = FlashAttentionConfig {
        block_size: 64,
        causal: false,
        scale,
    };

    group.bench_function("non_causal", |b| {
        b.iter(|| {
            black_box(
                flash_attention_forward(
                    black_box(&query),
                    black_box(&key),
                    black_box(&value),
                    black_box(config_non_causal),
                )
                .unwrap(),
            )
        })
    });

    // Causal
    let config_causal = FlashAttentionConfig {
        block_size: 64,
        causal: true,
        scale,
    };

    group.bench_function("causal", |b| {
        b.iter(|| {
            black_box(
                flash_attention_forward(
                    black_box(&query),
                    black_box(&key),
                    black_box(&value),
                    black_box(config_causal),
                )
                .unwrap(),
            )
        })
    });

    group.finish();
}

criterion_group!(
    benches,
    bench_flash_attention_vs_standard,
    bench_flash_attention_block_sizes,
    bench_causal_vs_non_causal
);
criterion_main!(benches);
