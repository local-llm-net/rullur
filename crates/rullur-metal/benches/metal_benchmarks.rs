//! Metal backend benchmarks

use criterion::{criterion_group, criterion_main};

fn metal_placeholder(_c: &mut criterion::Criterion) {
    // Placeholder - real benchmarks require macOS with Metal GPU
}

criterion_group!(benches, metal_placeholder);
criterion_main!(benches);
