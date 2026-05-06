//! Benchmark for .rullur format loading performance

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion};
use rullur_format::{DataType, MmapRullurReader, RullurMetadata, RullurWriter};
use tempfile::NamedTempFile;

fn create_test_file(num_tensors: usize, tensor_size: usize) -> (NamedTempFile, u64) {
    let temp_file = NamedTempFile::new().unwrap();

    let mut writer = RullurWriter::new(temp_file.path()).unwrap();

    let metadata = RullurMetadata {
        architecture: "BenchmarkModel".to_string(),
        hidden_size: 4096,
        num_layers: 32,
        num_heads: 32,
        num_kv_heads: 32,
        vocab_size: 32000,
        max_seq_len: 2048,
        tensor_count: num_tensors as u32,
        total_size: (num_tensors * tensor_size * 4) as u64,
        creation_time: 0,
        source_format: "benchmark".to_string(),
    };

    writer.set_metadata(metadata).unwrap();

    // Add tensors
    for i in 0..num_tensors {
        let data: Vec<u8> = (0..tensor_size * 4).map(|x| (x % 256) as u8).collect();
        let name = format!("tensor_{}", i);
        writer
            .add_tensor(&name, &data, &[tensor_size], DataType::F32)
            .unwrap();
    }

    let stats = writer.finalize().unwrap();
    let total_size = stats.total_size;

    (temp_file, total_size)
}

fn benchmark_mmap_loading(c: &mut Criterion) {
    let mut group = c.benchmark_group("mmap_loading");

    // Small model: 10 tensors, 1MB each
    let (small_file, small_size) = create_test_file(10, 250_000);
    group.bench_with_input(
        BenchmarkId::new("small", format!("{}MB", small_size / 1_000_000)),
        &small_file,
        |b, file| {
            b.iter(|| {
                let reader = MmapRullurReader::open(file.path()).unwrap();
                black_box(reader);
            });
        },
    );

    // Medium model: 100 tensors, 1MB each
    let (medium_file, medium_size) = create_test_file(100, 250_000);
    group.bench_with_input(
        BenchmarkId::new("medium", format!("{}MB", medium_size / 1_000_000)),
        &medium_file,
        |b, file| {
            b.iter(|| {
                let reader = MmapRullurReader::open(file.path()).unwrap();
                black_box(reader);
            });
        },
    );

    // Large model: 290 tensors (Llama-2-7B size), ~90MB
    let (large_file, large_size) = create_test_file(290, 320_000);
    group.bench_with_input(
        BenchmarkId::new("large", format!("{}MB", large_size / 1_000_000)),
        &large_file,
        |b, file| {
            b.iter(|| {
                let reader = MmapRullurReader::open(file.path()).unwrap();
                black_box(reader);
            });
        },
    );

    group.finish();
}

fn benchmark_tensor_access(c: &mut Criterion) {
    let mut group = c.benchmark_group("tensor_access");

    let (file, _) = create_test_file(100, 250_000);
    let reader = MmapRullurReader::open(file.path()).unwrap();

    group.bench_function("get_tensor_by_name", |b| {
        b.iter(|| {
            let tensor = reader.get_tensor("tensor_50").unwrap();
            black_box(tensor);
        });
    });

    let hash = rullur_format::format::hash_name("tensor_50");
    group.bench_function("get_tensor_by_hash", |b| {
        b.iter(|| {
            let tensor = reader.get_tensor_by_hash(hash).unwrap();
            black_box(tensor);
        });
    });

    group.finish();
}

criterion_group!(benches, benchmark_mmap_loading, benchmark_tensor_access);
criterion_main!(benches);
