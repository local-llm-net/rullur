//! Benchmark comparing dispatch overhead vs JIT compilation
//!
//! This simulates JIT behavior to demonstrate the tradeoffs

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion};
use rullur_core::{BackendType, DataType, Result, TensorShape};
use rullur_micro_ops::{MicroOpLibrary, MicroOpSignature, MicroOpType};
use std::collections::HashMap;
use std::sync::Mutex;
use std::thread;
use std::time::Duration;

// Dummy kernel executor
unsafe fn dummy_kernel(
    _inputs: &[*const u8],
    _outputs: &[*mut u8],
    _params: *const u8,
    _stream: *mut std::ffi::c_void,
) -> Result<()> {
    Ok(())
}

// Simulated JIT compiler
struct SimulatedJIT {
    cache: Mutex<HashMap<u64, u64>>, // hash -> "compiled code id"
    compilation_time_ms: u64,
}

impl SimulatedJIT {
    fn new(compilation_time_ms: u64) -> Self {
        Self {
            cache: Mutex::new(HashMap::new()),
            compilation_time_ms,
        }
    }

    fn lookup_or_compile(&self, signature_hash: u64) -> u64 {
        let mut cache = self.cache.lock().unwrap();

        if let Some(&code_id) = cache.get(&signature_hash) {
            // Cache hit - just return
            code_id
        } else {
            // Cache miss - simulate compilation
            drop(cache); // Release lock during "compilation"
            thread::sleep(Duration::from_millis(self.compilation_time_ms));

            let code_id = signature_hash; // Dummy compiled code
            let mut cache = self.cache.lock().unwrap();
            cache.insert(signature_hash, code_id);
            code_id
        }
    }

    fn lookup_warm(&self, signature_hash: u64) -> Option<u64> {
        let cache = self.cache.lock().unwrap();
        cache.get(&signature_hash).copied()
    }
}

fn bench_rullur_dispatch(c: &mut Criterion) {
    let library = MicroOpLibrary::new();

    // Register kernels for different batch sizes
    for batch_size in [1, 2, 4, 8, 16, 32] {
        let signature = MicroOpSignature::new(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: false,
                m: batch_size,
                n: 4096,
                k: 4096,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![
                TensorShape::new(vec![batch_size, 4096], DataType::F32),
                TensorShape::new(vec![4096, 4096], DataType::F32),
            ],
            BackendType::Cpu,
            DataType::F32,
        );

        library.register(signature, dummy_kernel, 100, 1.0);
    }

    c.bench_function("rullur_dispatch_cold", |b| {
        b.iter(|| {
            let sig = MicroOpSignature::new(
                MicroOpType::Gemm {
                    trans_a: false,
                    trans_b: false,
                    m: black_box(32),
                    n: 4096,
                    k: 4096,
                    alpha: 1.0,
                    beta: 0.0,
                },
                vec![
                    TensorShape::new(vec![32, 4096], DataType::F32),
                    TensorShape::new(vec![4096, 4096], DataType::F32),
                ],
                BackendType::Cpu,
                DataType::F32,
            );
            let _ = library.lookup(black_box(&sig));
        });
    });
}

fn bench_jit_warm_lookup(c: &mut Criterion) {
    let jit = SimulatedJIT::new(100); // 100ms compilation time

    // Pre-warm the cache
    for batch_size in [1, 2, 4, 8, 16, 32] {
        jit.lookup_or_compile(batch_size);
    }

    c.bench_function("jit_warm_lookup", |b| {
        b.iter(|| {
            let _ = jit.lookup_warm(black_box(32));
        });
    });
}

fn bench_dynamic_batching_scenario(c: &mut Criterion) {
    let mut group = c.benchmark_group("dynamic_batching");

    // Simulate continuous batching with varying batch sizes
    let batch_sequence = vec![1, 2, 4, 2, 8, 4, 16, 8, 1, 32, 16, 4, 2, 8, 1];

    // Rullur: All kernels pre-registered
    let rullur_lib = MicroOpLibrary::new();
    for &batch_size in &batch_sequence {
        let signature = MicroOpSignature::new(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: false,
                m: batch_size,
                n: 4096,
                k: 4096,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![
                TensorShape::new(vec![batch_size, 4096], DataType::F32),
                TensorShape::new(vec![4096, 4096], DataType::F32),
            ],
            BackendType::Cpu,
            DataType::F32,
        );
        rullur_lib.register(signature, dummy_kernel, 100, 1.0);
    }

    group.bench_function("rullur_15_varied_batches", |b| {
        b.iter(|| {
            for &batch_size in &batch_sequence {
                let sig = MicroOpSignature::new(
                    MicroOpType::Gemm {
                        trans_a: false,
                        trans_b: false,
                        m: batch_size,
                        n: 4096,
                        k: 4096,
                        alpha: 1.0,
                        beta: 0.0,
                    },
                    vec![
                        TensorShape::new(vec![batch_size, 4096], DataType::F32),
                        TensorShape::new(vec![4096, 4096], DataType::F32),
                    ],
                    BackendType::Cpu,
                    DataType::F32,
                );
                let _ = rullur_lib.lookup(&sig);
            }
        });
    });

    group.finish();
}

fn bench_amortization_analysis(c: &mut Criterion) {
    let mut group = c.benchmark_group("amortization");

    // Single shape, many calls (JIT best case)
    let rullur_lib = MicroOpLibrary::new();
    let signature = MicroOpSignature::new(
        MicroOpType::Gemm {
            trans_a: false,
            trans_b: false,
            m: 32,
            n: 4096,
            k: 4096,
            alpha: 1.0,
            beta: 0.0,
        },
        vec![
            TensorShape::new(vec![32, 4096], DataType::F32),
            TensorShape::new(vec![4096, 4096], DataType::F32),
        ],
        BackendType::Cpu,
        DataType::F32,
    );
    rullur_lib.register(signature.clone(), dummy_kernel, 100, 1.0);

    // Warm up Rullur cache
    for _ in 0..10 {
        let _ = rullur_lib.lookup(&signature);
    }

    for num_calls in [10, 100, 1000].iter() {
        group.bench_with_input(
            BenchmarkId::new("rullur_repeated", num_calls),
            num_calls,
            |b, &n| {
                b.iter(|| {
                    for _ in 0..n {
                        let _ = rullur_lib.lookup(&signature);
                    }
                });
            },
        );
    }

    group.finish();
}

fn bench_cache_comparison(c: &mut Criterion) {
    let mut group = c.benchmark_group("cache_efficiency");

    // Rullur with performance cache
    let rullur_lib = MicroOpLibrary::new();

    // Register 100 different operations
    for i in 0..100 {
        let signature = MicroOpSignature::new(
            MicroOpType::Gemm {
                trans_a: false,
                trans_b: false,
                m: 32,
                n: 1024 + i * 64,
                k: 1024 + i * 64,
                alpha: 1.0,
                beta: 0.0,
            },
            vec![
                TensorShape::new(vec![32, 1024 + i * 64], DataType::F32),
                TensorShape::new(vec![1024 + i * 64, 1024 + i * 64], DataType::F32),
            ],
            BackendType::Cpu,
            DataType::F32,
        );
        rullur_lib.register(signature, dummy_kernel, 100, 1.0);
    }

    // Create a realistic access pattern (Zipf-like distribution)
    let access_pattern: Vec<usize> = (0..1000)
        .map(|i| {
            if i % 10 < 5 {
                0 // 50% access to op 0
            } else if i % 10 < 8 {
                1 // 30% access to op 1
            } else if i % 10 < 9 {
                2 // 10% access to op 2
            } else {
                (i % 97) + 3 // 10% distributed across others
            }
        })
        .collect();

    group.bench_function("rullur_zipf_access", |b| {
        b.iter(|| {
            for &op_idx in &access_pattern {
                let n = 1024 + op_idx * 64;
                let sig = MicroOpSignature::new(
                    MicroOpType::Gemm {
                        trans_a: false,
                        trans_b: false,
                        m: 32,
                        n,
                        k: n,
                        alpha: 1.0,
                        beta: 0.0,
                    },
                    vec![
                        TensorShape::new(vec![32, n], DataType::F32),
                        TensorShape::new(vec![n, n], DataType::F32),
                    ],
                    BackendType::Cpu,
                    DataType::F32,
                );
                let _ = rullur_lib.lookup(&sig);
            }
        });
    });

    group.finish();
}

criterion_group!(
    benches,
    bench_rullur_dispatch,
    bench_jit_warm_lookup,
    bench_dynamic_batching_scenario,
    bench_amortization_analysis,
    bench_cache_comparison,
);
criterion_main!(benches);
