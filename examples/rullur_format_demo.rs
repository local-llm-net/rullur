//! Demo of the .rullur format
//!
//! This example demonstrates creating and loading .rullur files
//! with zero-copy memory-mapped access.

use rullur_format::{DataType, MmapRullurReader, RullurMetadata, RullurReader, RullurWriter};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("=== Rullur Format Demo ===\n");

    // Create a temporary .rullur file
    let temp_path = "/tmp/demo.rullur";

    // 1. Create some sample tensor data
    println!("1. Creating sample tensors...");
    let weights: Vec<f32> = (0..1000).map(|i| i as f32 * 0.01).collect();
    let weights_bytes: Vec<u8> = weights.iter().flat_map(|&f| f.to_le_bytes()).collect();

    let bias: Vec<f32> = (0..100).map(|i| i as f32 * 0.1).collect();
    let bias_bytes: Vec<u8> = bias.iter().flat_map(|&f| f.to_le_bytes()).collect();

    println!("   - Created weight tensor: {} elements", weights.len());
    println!("   - Created bias tensor: {} elements\n", bias.len());

    // 2. Write .rullur file
    println!("2. Writing .rullur file...");
    let start = std::time::Instant::now();
    {
        let mut writer = RullurWriter::new(temp_path)?;

        let metadata = RullurMetadata {
            architecture: "DemoModel".to_string(),
            hidden_size: 128,
            num_layers: 2,
            num_heads: 4,
            num_kv_heads: 4,
            vocab_size: 1000,
            max_seq_len: 512,
            tensor_count: 2,
            total_size: (weights_bytes.len() + bias_bytes.len()) as u64,
            creation_time: std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)?
                .as_secs(),
            source_format: "demo".to_string(),
        };

        writer.set_metadata(metadata)?;
        writer.add_tensor("model.weight", &weights_bytes, &[10, 100], DataType::F32)?;
        writer.add_tensor("model.bias", &bias_bytes, &[100], DataType::F32)?;

        let stats = writer.finalize()?;
        println!("   ✓ Written {} tensors", stats.total_tensors);
        println!("   ✓ Total size: {} bytes", stats.total_size);
        println!("   ✓ Header size: {} bytes", stats.header_size);
    }
    let write_time = start.elapsed();
    println!(
        "   ✓ Write time: {:.2}ms\n",
        write_time.as_secs_f64() * 1000.0
    );

    // 3. Read with standard reader
    println!("3. Reading with standard reader...");
    let start = std::time::Instant::now();
    {
        let mut reader = RullurReader::open(temp_path)?;
        println!("   ✓ Architecture: {}", reader.metadata().architecture);
        println!("   ✓ Tensor count: {}", reader.tensor_count());

        let weight_data = reader.read_tensor("model.weight")?;
        let bias_data = reader.read_tensor("model.bias")?;

        println!("   ✓ Read weight: {} bytes", weight_data.len());
        println!("   ✓ Read bias: {} bytes", bias_data.len());
    }
    let read_time = start.elapsed();
    println!(
        "   ✓ Read time: {:.2}ms\n",
        read_time.as_secs_f64() * 1000.0
    );

    // 4. Read with memory-mapped reader (zero-copy)
    println!("4. Reading with memory-mapped reader (zero-copy)...");
    let start = std::time::Instant::now();
    {
        let reader = MmapRullurReader::open(temp_path)?;
        println!(
            "   ✓ Architecture: {}",
            reader.metadata().architecture.as_str()
        );
        println!("   ✓ Tensor count: {}", reader.tensor_count());

        let weight_tensor = reader.get_tensor("model.weight")?;
        let bias_tensor = reader.get_tensor("model.bias")?;

        println!("   ✓ Weight shape: {:?}", weight_tensor.shape());
        println!("   ✓ Weight dtype: {:?}", weight_tensor.dtype());
        println!("   ✓ Bias shape: {:?}", bias_tensor.shape());

        // Zero-copy access to f32 data
        let weight_floats = weight_tensor.as_f32_slice()?;
        let bias_floats = bias_tensor.as_f32_slice()?;

        println!("   ✓ Weight[0]: {}", weight_floats[0]);
        println!("   ✓ Weight[999]: {}", weight_floats[999]);
        println!("   ✓ Bias[0]: {}", bias_floats[0]);
        println!("   ✓ Bias[99]: {}", bias_floats[99]);
    }
    let mmap_time = start.elapsed();
    println!(
        "   ✓ Memory-mapped load time: {:.2}ms\n",
        mmap_time.as_secs_f64() * 1000.0
    );

    // 5. Benchmark repeated loads (cached)
    println!("5. Benchmarking cached loads...");
    let iterations = 100;
    let start = std::time::Instant::now();
    for _ in 0..iterations {
        let _reader = MmapRullurReader::open(temp_path)?;
    }
    let cached_time = start.elapsed();
    let avg_cached = cached_time.as_secs_f64() * 1000.0 / iterations as f64;
    println!(
        "   ✓ Average cached load time: {:.3}ms ({} iterations)\n",
        avg_cached, iterations
    );

    // 6. Performance summary
    println!("=== Performance Summary ===");
    println!(
        "Write time:           {:.2}ms",
        write_time.as_secs_f64() * 1000.0
    );
    println!(
        "Standard read:        {:.2}ms",
        read_time.as_secs_f64() * 1000.0
    );
    println!(
        "Memory-mapped (1st):  {:.2}ms",
        mmap_time.as_secs_f64() * 1000.0
    );
    println!("Memory-mapped (avg):  {:.3}ms", avg_cached);
    println!(
        "\nSpeedup (mmap vs standard): {:.1}x",
        read_time.as_secs_f64() / mmap_time.as_secs_f64()
    );
    println!(
        "Speedup (cached):           {:.1}x",
        read_time.as_secs_f64() * 1000.0 / avg_cached
    );

    // Cleanup
    std::fs::remove_file(temp_path)?;
    println!("\n✓ Demo complete!");

    Ok(())
}
