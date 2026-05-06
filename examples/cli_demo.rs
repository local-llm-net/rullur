//! Demo for testing the CLI tool

use std::io::Write;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Create a test SafeTensors file
    let test_file = "/tmp/test_model.safetensors";
    let mut file = std::fs::File::create(test_file)?;

    // Create JSON metadata with model info
    let json = r#"{
        "__metadata__": {
            "architecture": "TestModel",
            "hidden_size": "256",
            "num_layers": "4",
            "num_attention_heads": "8",
            "vocab_size": "10000"
        },
        "layer.0.weight": {
            "dtype": "F32",
            "shape": [256, 256],
            "data_offsets": [0, 262144]
        },
        "layer.0.bias": {
            "dtype": "F32",
            "shape": [256],
            "data_offsets": [262144, 263168]
        },
        "layer.1.weight": {
            "dtype": "F32",
            "shape": [256, 256],
            "data_offsets": [263168, 525312]
        },
        "layer.1.bias": {
            "dtype": "F32",
            "shape": [256],
            "data_offsets": [525312, 526336]
        }
    }"#;

    // Write header (8 bytes: size of JSON)
    let header_size = json.len() as u64;
    file.write_all(&header_size.to_le_bytes())?;

    // Write JSON
    file.write_all(json.as_bytes())?;

    // Write tensor data
    // layer.0.weight: 256*256 = 65536 floats = 262144 bytes
    let weight_data: Vec<f32> = (0..65536).map(|i| (i as f32) * 0.001).collect();
    for &f in &weight_data {
        file.write_all(&f.to_le_bytes())?;
    }

    // layer.0.bias: 256 floats = 1024 bytes
    let bias_data: Vec<f32> = (0..256).map(|i| (i as f32) * 0.01).collect();
    for &f in &bias_data {
        file.write_all(&f.to_le_bytes())?;
    }

    // layer.1.weight: 256*256 = 65536 floats = 262144 bytes
    for &f in &weight_data {
        file.write_all(&f.to_le_bytes())?;
    }

    // layer.1.bias: 256 floats = 1024 bytes
    for &f in &bias_data {
        file.write_all(&f.to_le_bytes())?;
    }

    file.flush()?;

    println!("✓ Created test SafeTensors file: {}", test_file);
    println!("  Size: {} bytes", std::fs::metadata(test_file)?.len());
    println!();
    println!("Now you can test the CLI:");
    println!();
    println!("  # Convert to .rullur");
    println!(
        "  cargo run -p rullur-cli -- convert -i {} -o /tmp/test_model.rullur -v",
        test_file
    );
    println!();
    println!("  # Show info");
    println!("  cargo run -p rullur-cli -- info /tmp/test_model.rullur");
    println!();
    println!("  # Validate");
    println!("  cargo run -p rullur-cli -- validate /tmp/test_model.rullur");
    println!();
    println!("  # Benchmark");
    println!("  cargo run -p rullur-cli -- benchmark /tmp/test_model.rullur");
    println!();

    Ok(())
}
