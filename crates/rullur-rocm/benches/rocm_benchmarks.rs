//! ROCm Performance Benchmarks
//!
//! Comprehensive benchmarking suite for AMD GPU kernels.
//!
//! Run with: cargo bench --package rullur-rocm --features rocm

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion, Throughput};
use rullur_rocm::{ffi, HipContext, HipDeviceMemory};
use std::time::Duration;

// ============================================================================
// Helper Functions
// ============================================================================

fn setup_flash_attention(
    batch_size: usize,
    num_heads: usize,
    seq_len: usize,
    head_dim: usize,
) -> (HipContext, HipDeviceMemory, HipDeviceMemory, HipDeviceMemory, HipDeviceMemory) {
    let ctx = HipContext::new(1).expect("Failed to create HIP context");

    let size = batch_size * num_heads * seq_len * head_dim * 4; // 4 bytes per f32

    let d_q = HipDeviceMemory::allocate(size).unwrap();
    let d_k = HipDeviceMemory::allocate(size).unwrap();
    let d_v = HipDeviceMemory::allocate(size).unwrap();
    let d_o = HipDeviceMemory::allocate(size).unwrap();

    (ctx, d_q, d_k, d_v, d_o)
}

// ============================================================================
// Flash Attention Benchmarks
// ============================================================================

fn bench_flash_attention_fp32(c: &mut Criterion) {
    let mut group = c.benchmark_group("flash_attention_fp32");
    group.measurement_time(Duration::from_secs(10));

    let batch_size = 1;
    let num_heads = 12;
    let head_dim = 64;

    for seq_len in [128, 256, 512, 1024, 2048].iter() {
        let (ctx, d_q, d_k, d_v, d_o) = setup_flash_attention(batch_size, num_heads, *seq_len, head_dim);
        let stream = ctx.get_stream();

        // Calculate throughput: ops per iteration
        // Attention is O(n²d) for naive, but Flash Attention is O(nd)
        let ops = batch_size * num_heads * seq_len * seq_len * head_dim * 2; // 2 for multiply-add
        group.throughput(Throughput::Elements(ops as u64));

        group.bench_with_input(
            BenchmarkId::from_parameter(seq_len),
            seq_len,
            |b, _| {
                b.iter(|| {
                    let scale = 1.0 / (head_dim as f32).sqrt();

                    unsafe {
                        ffi::launch_flash_attention_fp32(
                            d_q.as_ptr() as *const f32,
                            d_k.as_ptr() as *const f32,
                            d_v.as_ptr() as *const f32,
                            d_o.as_ptr() as *mut f32,
                            black_box(batch_size as i32),
                            black_box(num_heads as i32),
                            black_box(*seq_len as i32),
                            black_box(head_dim as i32),
                            black_box(scale),
                            true, // causal
                            stream.as_ptr(),
                        );
                    }

                    stream.synchronize().unwrap();
                });
            },
        );
    }

    group.finish();
}

fn bench_flash_attention_fp16(c: &mut Criterion) {
    let mut group = c.benchmark_group("flash_attention_fp16");
    group.measurement_time(Duration::from_secs(10));

    let batch_size = 1;
    let num_heads = 12;
    let head_dim = 64;

    for seq_len in [128, 256, 512, 1024, 2048].iter() {
        let (ctx, d_q, d_k, d_v, d_o) = setup_flash_attention(batch_size, num_heads, *seq_len, head_dim);
        let stream = ctx.get_stream();

        let ops = batch_size * num_heads * seq_len * seq_len * head_dim * 2;
        group.throughput(Throughput::Elements(ops as u64));

        group.bench_with_input(
            BenchmarkId::from_parameter(seq_len),
            seq_len,
            |b, _| {
                b.iter(|| {
                    let scale = 1.0 / (head_dim as f32).sqrt();

                    unsafe {
                        ffi::launch_flash_attention_fp16(
                            d_q.as_ptr(),
                            d_k.as_ptr(),
                            d_v.as_ptr(),
                            d_o.as_ptr(),
                            black_box(batch_size as i32),
                            black_box(num_heads as i32),
                            black_box(*seq_len as i32),
                            black_box(head_dim as i32),
                            black_box(scale),
                            true,
                            stream.as_ptr(),
                        );
                    }

                    stream.synchronize().unwrap();
                });
            },
        );
    }

    group.finish();
}

// ============================================================================
// RMSNorm Benchmarks
// ============================================================================

fn bench_rmsnorm_fp32(c: &mut Criterion) {
    let mut group = c.benchmark_group("rmsnorm_fp32");
    group.measurement_time(Duration::from_secs(5));

    let ctx = HipContext::new(1).unwrap();
    let stream = ctx.get_stream();

    for hidden_size in [768, 1024, 2048, 4096, 8192].iter() {
        let m = 1; // batch size
        let n = *hidden_size;

        let size = m * n * 4; // 4 bytes per f32
        let d_input = HipDeviceMemory::allocate(size).unwrap();
        let d_weight = HipDeviceMemory::allocate(n * 4).unwrap();
        let d_output = HipDeviceMemory::allocate(size).unwrap();

        // Throughput: elements processed
        group.throughput(Throughput::Elements((m * n) as u64));

        group.bench_with_input(
            BenchmarkId::from_parameter(hidden_size),
            hidden_size,
            |b, _| {
                b.iter(|| {
                    unsafe {
                        ffi::launch_rmsnorm_fp32(
                            d_input.as_ptr() as *const f32,
                            d_weight.as_ptr() as *const f32,
                            d_output.as_ptr() as *mut f32,
                            black_box(m as i32),
                            black_box(n as i32),
                            black_box(1e-5),
                            stream.as_ptr(),
                        );
                    }

                    stream.synchronize().unwrap();
                });
            },
        );
    }

    group.finish();
}

// ============================================================================
// RoPE Benchmarks
// ============================================================================

fn bench_rope_fp32(c: &mut Criterion) {
    let mut group = c.benchmark_group("rope_fp32");
    group.measurement_time(Duration::from_secs(5));

    let ctx = HipContext::new(1).unwrap();
    let stream = ctx.get_stream();

    let batch_size = 1;
    let num_heads = 32;
    let head_dim = 128;

    for seq_len in [128, 256, 512, 1024, 2048].iter() {
        let total = batch_size * *seq_len * num_heads * head_dim;
        let size = total * 4;

        let d_input = HipDeviceMemory::allocate(size).unwrap();
        let d_output = HipDeviceMemory::allocate(size).unwrap();
        let d_cos = HipDeviceMemory::allocate(*seq_len * (head_dim / 2) * 4).unwrap();
        let d_sin = HipDeviceMemory::allocate(*seq_len * (head_dim / 2) * 4).unwrap();

        group.throughput(Throughput::Elements(total as u64));

        group.bench_with_input(
            BenchmarkId::from_parameter(seq_len),
            seq_len,
            |b, _| {
                b.iter(|| {
                    unsafe {
                        ffi::launch_rope_forward_fp32(
                            d_input.as_ptr() as *const f32,
                            d_output.as_ptr() as *mut f32,
                            d_cos.as_ptr() as *const f32,
                            d_sin.as_ptr() as *const f32,
                            black_box(batch_size as i32),
                            black_box(*seq_len as i32),
                            black_box(num_heads as i32),
                            black_box(head_dim as i32),
                            stream.as_ptr(),
                        );
                    }

                    stream.synchronize().unwrap();
                });
            },
        );
    }

    group.finish();
}

// ============================================================================
// INT8 GEMM Benchmarks
// ============================================================================

fn bench_int8_gemm(c: &mut Criterion) {
    let mut group = c.benchmark_group("int8_gemm");
    group.measurement_time(Duration::from_secs(10));

    let ctx = HipContext::new(1).unwrap();
    let stream = ctx.get_stream();

    for size in [512, 1024, 2048, 4096].iter() {
        let m = 1;
        let n = *size;
        let k = *size;
        let group_size = 128;

        let d_a = HipDeviceMemory::allocate(m * k * 4).unwrap();
        let d_w = HipDeviceMemory::allocate(n * k).unwrap(); // INT8
        let d_scales = HipDeviceMemory::allocate(n * (k / group_size) * 4).unwrap();
        let d_c = HipDeviceMemory::allocate(m * n * 4).unwrap();

        // GEMM: 2*M*N*K ops (multiply-add)
        let ops = 2 * m * n * k;
        group.throughput(Throughput::Elements(ops as u64));

        group.bench_with_input(
            BenchmarkId::from_parameter(size),
            size,
            |b, _| {
                b.iter(|| {
                    unsafe {
                        ffi::launch_int8_gemm_fp32(
                            d_a.as_ptr() as *const f32,
                            d_w.as_ptr() as *const i8,
                            d_scales.as_ptr() as *const f32,
                            std::ptr::null(), // no zeros
                            std::ptr::null(), // no bias
                            d_c.as_ptr() as *mut f32,
                            black_box(m as i32),
                            black_box(n as i32),
                            black_box(k as i32),
                            black_box(group_size as i32),
                            true, // use vectorized
                            stream.as_ptr(),
                        );
                    }

                    stream.synchronize().unwrap();
                });
            },
        );
    }

    group.finish();
}

// ============================================================================
// Memory Bandwidth Benchmark
// ============================================================================

fn bench_memory_bandwidth(c: &mut Criterion) {
    let mut group = c.benchmark_group("memory_bandwidth");
    group.measurement_time(Duration::from_secs(5));

    let ctx = HipContext::new(1).unwrap();
    let stream = ctx.get_stream();

    for size_mb in [1, 10, 100, 500, 1000].iter() {
        let size_bytes = size_mb * 1024 * 1024;
        let mut d_mem = HipDeviceMemory::allocate(size_bytes).unwrap();

        let host_data = vec![42u8; size_bytes];

        group.throughput(Throughput::Bytes(size_bytes as u64));

        group.bench_with_input(
            BenchmarkId::new("host_to_device", size_mb),
            size_mb,
            |b, _| {
                b.iter(|| {
                    d_mem.copy_from_host_async(&host_data, &stream).unwrap();
                    stream.synchronize().unwrap();
                });
            },
        );

        let mut result = vec![0u8; size_bytes];
        group.bench_with_input(
            BenchmarkId::new("device_to_host", size_mb),
            size_mb,
            |b, _| {
                b.iter(|| {
                    d_mem.copy_to_host(&mut result).unwrap();
                });
            },
        );
    }

    group.finish();
}

// ============================================================================
// Benchmark Groups
// ============================================================================

criterion_group!(
    name = flash_attention;
    config = Criterion::default();
    targets = bench_flash_attention_fp32, bench_flash_attention_fp16
);

criterion_group!(
    name = fused_ops;
    config = Criterion::default();
    targets = bench_rmsnorm_fp32
);

criterion_group!(
    name = rope;
    config = Criterion::default();
    targets = bench_rope_fp32
);

criterion_group!(
    name = quantization;
    config = Criterion::default();
    targets = bench_int8_gemm
);

criterion_group!(
    name = memory;
    config = Criterion::default();
    targets = bench_memory_bandwidth
);

criterion_main!(flash_attention, fused_ops, rope, quantization, memory);
