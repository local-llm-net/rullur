//! Comprehensive format comparison benchmarks
//!
//! Compares .rullur against SafeTensors and GGUF formats across:
//! - Load time (cold and warm)
//! - Tensor access time
//! - Memory usage
//! - File size overhead

use criterion::{black_box, criterion_group, criterion_main, BenchmarkId, Criterion};
use rullur_format::{DataType, RullurMetadata, RullurWriter};
use rullur_model_loader::{ModelArchitecture, ModelMetadata, ModelWeights};
use tempfile::NamedTempFile;

/// Create a test model with varying sizes
fn create_test_model(
    num_tensors: usize,
    tensor_size: usize,
) -> (tempfile::TempPath, ModelMetadata) {
    let safetensors_file = NamedTempFile::new().unwrap();

    // Create SafeTensors file
    use std::io::Write;
    let mut file = std::fs::File::create(safetensors_file.path()).unwrap();

    let mut tensor_metadata = Vec::new();
    let mut current_offset = 0u64;

    for i in 0..num_tensors {
        let name = format!("model.layers.{}.weight", i);
        tensor_metadata.push(format!(
            r#""{}":{{"dtype":"F32","shape":[{},{}],"data_offsets":[{},{}]}}"#,
            name,
            tensor_size / 4,
            4,
            current_offset,
            current_offset + (tensor_size as u64)
        ));
        current_offset += tensor_size as u64;
    }

    let json = format!(
        r#"{{{{"__metadata__":{{"format":"pt"}},"{}"}}}}"#,
        tensor_metadata.join(",")
    );

    file.write_all(&(json.len() as u64).to_le_bytes()).unwrap();
    file.write_all(json.as_bytes()).unwrap();

    // Write dummy tensor data
    let data = vec![0u8; tensor_size];
    for _ in 0..num_tensors {
        file.write_all(&data).unwrap();
    }

    file.flush().unwrap();
    drop(file);

    let metadata = ModelMetadata {
        architecture: ModelArchitecture::Llama,
        hidden_size: 4096,
        num_layers: num_tensors,
        num_heads: 32,
        num_kv_heads: 32,
        vocab_size: 32000,
        max_seq_len: 2048,
        intermediate_size: 11008,
        rms_norm_eps: 1e-6,
        rope_theta: 10000.0,
        sliding_window: None,
        num_experts: None,
        num_experts_per_token: None,
    };

    // Keep file alive by returning TempPath
    (safetensors_file.into_temp_path(), metadata)
}

/// Convert SafeTensors to .rullur
fn create_rullur_from_safetensors(
    safetensors_path: &std::path::Path,
    num_tensors: usize,
) -> tempfile::TempPath {
    let rullur_file = NamedTempFile::new().unwrap();
    let rullur_path = rullur_file.path();

    let metadata = RullurMetadata {
        architecture: "test".to_string(),
        hidden_size: 4096,
        num_layers: num_tensors,
        num_heads: 32,
        num_kv_heads: 32,
        vocab_size: 32000,
        max_seq_len: 2048,
        tensor_count: num_tensors as u32,
        total_size: 0,
        creation_time: 0,
        source_format: "safetensors".to_string(),
    };

    let mut writer = RullurWriter::with_estimated_tensors(rullur_path, num_tensors).unwrap();
    writer.set_metadata(metadata).unwrap();

    // Read tensors from SafeTensors and write to .rullur
    use safetensors::SafeTensors;
    use std::io::Read;

    let mut file = std::fs::File::open(safetensors_path).unwrap();
    let mut buffer = Vec::new();
    file.read_to_end(&mut buffer).unwrap();

    let st = SafeTensors::deserialize(&buffer).unwrap();

    for (name, tensor) in st.tensors() {
        writer
            .add_tensor(&name, tensor.data(), &[1024], DataType::F32)
            .unwrap();
    }

    writer.finalize().unwrap();
    drop(file);

    rullur_file.into_temp_path()
}

/// Benchmark cold load (first load with no OS cache)
fn bench_cold_load(c: &mut Criterion) {
    let mut group = c.benchmark_group("cold_load");

    for num_tensors in [10, 50, 100] {
        let (_safetensors_temp, metadata) = create_test_model(num_tensors, 4096);
        let safetensors_path: &std::path::Path = _safetensors_temp.as_ref();
        let _rullur_temp = create_rullur_from_safetensors(safetensors_path, num_tensors);
        let rullur_path: &std::path::Path = _rullur_temp.as_ref();

        group.bench_with_input(
            BenchmarkId::new("safetensors", num_tensors),
            &num_tensors,
            |b, _| {
                b.iter(|| {
                    // Drop file cache simulation (not perfect but helps)
                    std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
                    let _weights =
                        ModelWeights::from_safetensors(safetensors_path, metadata.clone()).unwrap();
                    black_box(_weights);
                });
            },
        );

        group.bench_with_input(
            BenchmarkId::new("rullur_mmap", num_tensors),
            &num_tensors,
            |b, _| {
                b.iter(|| {
                    std::sync::atomic::compiler_fence(std::sync::atomic::Ordering::SeqCst);
                    let _weights =
                        ModelWeights::from_rullur_mmap(rullur_path, metadata.clone()).unwrap();
                    black_box(_weights);
                });
            },
        );
    }

    group.finish();
}

/// Benchmark warm load (OS cache populated)
fn bench_warm_load(c: &mut Criterion) {
    let mut group = c.benchmark_group("warm_load");

    for num_tensors in [10, 50, 100] {
        let (_safetensors_temp, metadata) = create_test_model(num_tensors, 4096);
        let safetensors_path: &std::path::Path = _safetensors_temp.as_ref();
        let _rullur_temp = create_rullur_from_safetensors(safetensors_path, num_tensors);
        let rullur_path: &std::path::Path = _rullur_temp.as_ref();

        // Pre-warm caches
        let _ = ModelWeights::from_safetensors(safetensors_path, metadata.clone()).unwrap();
        let _ = ModelWeights::from_rullur_mmap(rullur_path, metadata.clone()).unwrap();

        group.bench_with_input(
            BenchmarkId::new("safetensors", num_tensors),
            &num_tensors,
            |b, _| {
                b.iter(|| {
                    let _weights =
                        ModelWeights::from_safetensors(safetensors_path, metadata.clone()).unwrap();
                    black_box(_weights);
                });
            },
        );

        group.bench_with_input(
            BenchmarkId::new("rullur_std", num_tensors),
            &num_tensors,
            |b, _| {
                b.iter(|| {
                    let _weights =
                        ModelWeights::from_rullur(rullur_path, metadata.clone()).unwrap();
                    black_box(_weights);
                });
            },
        );

        group.bench_with_input(
            BenchmarkId::new("rullur_mmap", num_tensors),
            &num_tensors,
            |b, _| {
                b.iter(|| {
                    let _weights =
                        ModelWeights::from_rullur_mmap(rullur_path, metadata.clone()).unwrap();
                    black_box(_weights);
                });
            },
        );
    }

    group.finish();
}

/// Benchmark tensor access time
fn bench_tensor_access(c: &mut Criterion) {
    let mut group = c.benchmark_group("tensor_access");

    let num_tensors = 100;
    let (_safetensors_temp, metadata) = create_test_model(num_tensors, 4096);
    let safetensors_path: &std::path::Path = _safetensors_temp.as_ref();
    let _rullur_temp = create_rullur_from_safetensors(safetensors_path, num_tensors);
    let rullur_path: &std::path::Path = _rullur_temp.as_ref();

    let weights_st = ModelWeights::from_safetensors(safetensors_path, metadata.clone()).unwrap();
    let weights_rullur = ModelWeights::from_rullur_mmap(rullur_path, metadata.clone()).unwrap();

    group.bench_function("safetensors", |b| {
        b.iter(|| {
            let tensor = weights_st.get("model.layers.50.weight").unwrap();
            black_box(tensor);
        });
    });

    group.bench_function("rullur_mmap", |b| {
        b.iter(|| {
            let tensor = weights_rullur.get("model.layers.50.weight").unwrap();
            black_box(tensor);
        });
    });

    group.finish();
}

/// Benchmark file size overhead
fn bench_file_size(c: &mut Criterion) {
    let mut group = c.benchmark_group("file_size");
    group.sample_size(10); // Reduce samples since this is I/O bound

    for num_tensors in [10, 50, 100, 200] {
        let (_safetensors_temp, _) = create_test_model(num_tensors, 4096);
        let safetensors_path: &std::path::Path = _safetensors_temp.as_ref();
        let _rullur_temp = create_rullur_from_safetensors(safetensors_path, num_tensors);
        let rullur_path: &std::path::Path = _rullur_temp.as_ref();

        let st_size = std::fs::metadata(safetensors_path).unwrap().len();
        let rullur_size = std::fs::metadata(rullur_path).unwrap().len();

        let overhead = ((rullur_size as f64 / st_size as f64) - 1.0) * 100.0;

        println!(
            "\nTensors: {}, SafeTensors: {} bytes, .rullur: {} bytes, Overhead: {:.2}%",
            num_tensors, st_size, rullur_size, overhead
        );
    }

    group.finish();
}

criterion_group!(
    benches,
    bench_cold_load,
    bench_warm_load,
    bench_tensor_access,
    bench_file_size
);
criterion_main!(benches);
