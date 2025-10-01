//! Benchmark for micro-op dispatch overhead
//!
//! Target: <100ns dispatch overhead

use criterion::{black_box, criterion_group, criterion_main, Criterion};
use rullur_core::{BackendType, DataType, Result, TensorShape};
use rullur_micro_ops::{MicroOpLibrary, MicroOpSignature, MicroOpType};

// Dummy kernel executor for benchmarking
unsafe fn dummy_kernel(
    _inputs: &[*const u8],
    _outputs: &[*mut u8],
    _params: *const u8,
    _stream: *mut std::ffi::c_void,
) -> Result<()> {
    Ok(())
}

fn bench_dispatch_exact_match(c: &mut Criterion) {
    let library = MicroOpLibrary::new();

    // Register a GEMM kernel
    let signature = MicroOpSignature::new(
        MicroOpType::Gemm {
            trans_a: false,
            trans_b: false,
            m: 1024,
            n: 1024,
            k: 1024,
            alpha: 1.0,
            beta: 0.0,
        },
        vec![
            TensorShape::new(vec![1024, 1024], DataType::F32),
            TensorShape::new(vec![1024, 1024], DataType::F32),
        ],
        BackendType::Cpu,
        DataType::F32,
    );

    library.register(signature.clone(), dummy_kernel, 100, 1.0);

    // Benchmark exact match lookup
    c.bench_function("dispatch_exact_match", |b| {
        b.iter(|| {
            let _ = library.lookup(black_box(&signature));
        });
    });
}

fn bench_dispatch_cache_hit(c: &mut Criterion) {
    let library = MicroOpLibrary::new();

    // Register a kernel
    let signature = MicroOpSignature::new(
        MicroOpType::RmsNorm {
            eps: 1e-5,
            hidden_size: 4096,
        },
        vec![TensorShape::new(vec![1, 4096], DataType::F32)],
        BackendType::Cpu,
        DataType::F32,
    );

    library.register(signature.clone(), dummy_kernel, 100, 1.0);

    // Warm up the performance cache
    for _ in 0..10 {
        let _ = library.lookup(&signature);
    }

    c.bench_function("dispatch_cache_hit", |b| {
        b.iter(|| {
            let _ = library.lookup(black_box(&signature));
        });
    });
}

fn bench_signature_creation(c: &mut Criterion) {
    c.bench_function("signature_creation_gemm", |b| {
        b.iter(|| {
            MicroOpSignature::new(
                black_box(MicroOpType::Gemm {
                    trans_a: false,
                    trans_b: false,
                    m: 1024,
                    n: 1024,
                    k: 1024,
                    alpha: 1.0,
                    beta: 0.0,
                }),
                black_box(vec![
                    TensorShape::new(vec![1024, 1024], DataType::F32),
                    TensorShape::new(vec![1024, 1024], DataType::F32),
                ]),
                black_box(BackendType::Cpu),
                black_box(DataType::F32),
            )
        });
    });
}

fn bench_dispatch_multiple_candidates(c: &mut Criterion) {
    let library = MicroOpLibrary::new();

    // Register multiple GEMM implementations with different priorities
    for priority in [50, 75, 100, 125, 150] {
        let signature = MicroOpSignature::new(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: false,
                m: 256,
                n: 256,
                k: 256,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![
                TensorShape::new(vec![256, 256], DataType::F32),
                TensorShape::new(vec![256, 256], DataType::F32),
            ],
            BackendType::Cpu,
            DataType::F32,
        );

        library.register(signature, dummy_kernel, priority, 1.0);
    }

    let lookup_sig = MicroOpSignature::new(
        MicroOpType::Gemm {
            trans_a: false,
            trans_b: false,
            m: 256,
            n: 256,
            k: 256,
            alpha: 1.0,
            beta: 0.0,
        },
        vec![
            TensorShape::new(vec![256, 256], DataType::F32),
            TensorShape::new(vec![256, 256], DataType::F32),
        ],
        BackendType::Cpu,
        DataType::F32,
    );

    c.bench_function("dispatch_multiple_candidates", |b| {
        b.iter(|| {
            let _ = library.lookup(black_box(&lookup_sig));
        });
    });
}

criterion_group!(
    benches,
    bench_dispatch_exact_match,
    bench_dispatch_cache_hit,
    bench_signature_creation,
    bench_dispatch_multiple_candidates,
);
criterion_main!(benches);
