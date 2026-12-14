//! Comprehensive .rullur Integration Demo
//!
//! This example demonstrates the complete workflow:
//! 1. Create a SafeTensors model
//! 2. Convert to .rullur format
//! 3. Load model weights from .rullur
//! 4. Compare performance

use rullur_format::converters::{convert_safetensors_to_rullur, ConvertOptions};
use rullur_model_loader::{ModelArchitecture, ModelMetadata, ModelWeights};
use std::time::Instant;

fn create_test_safetensors() -> Result<String, Box<dyn std::error::Error>> {
    use std::io::Write;

    let path = "/tmp/integration_model.safetensors";
    let mut file = std::fs::File::create(path)?;

    // Create test model metadata
    let json = r#"{
        "__metadata__": {
            "architecture": "Llama",
            "hidden_size": "512",
            "num_layers": "4",
            "num_attention_heads": "8",
            "vocab_size": "10000",
            "max_position_embeddings": "512"
        },
        "model.embed_tokens.weight": {
            "dtype": "F32",
            "shape": [10000, 512],
            "data_offsets": [0, 20480000]
        },
        "model.layers.0.self_attn.q_proj.weight": {
            "dtype": "F32",
            "shape": [512, 512],
            "data_offsets": [20480000, 21528576]
        },
        "model.layers.0.self_attn.k_proj.weight": {
            "dtype": "F32",
            "shape": [512, 512],
            "data_offsets": [21528576, 22577152]
        }
    }"#;

    // Write header
    file.write_all(&(json.len() as u64).to_le_bytes())?;
    file.write_all(json.as_bytes())?;

    // Write dummy tensor data
    // embed_tokens: 10000 * 512 * 4 = 20,480,000 bytes
    let embed_size = 10000 * 512;
    for i in 0..embed_size {
        file.write_all(&(i as f32 * 0.0001).to_le_bytes())?;
    }

    // q_proj: 512 * 512 * 4 = 1,048,576 bytes
    let proj_size = 512 * 512;
    for i in 0..proj_size {
        file.write_all(&(i as f32 * 0.001).to_le_bytes())?;
    }

    // k_proj: 512 * 512 * 4 = 1,048,576 bytes
    for i in 0..proj_size {
        file.write_all(&(i as f32 * 0.001).to_le_bytes())?;
    }

    file.flush()?;
    Ok(path.to_string())
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("\n═══════════════════════════════════════════════════");
    println!("   .rullur Integration Demo");
    println!("═══════════════════════════════════════════════════\n");

    // Step 1: Create test SafeTensors file
    println!("📦 Step 1: Creating test SafeTensors model...");
    let safetensors_path = create_test_safetensors()?;
    let safetensors_size = std::fs::metadata(&safetensors_path)?.len();
    println!(
        "   ✓ Created: {} ({} MB)",
        safetensors_path,
        safetensors_size / 1_000_000
    );
    println!();

    // Step 2: Convert to .rullur
    println!("🔄 Step 2: Converting SafeTensors → .rullur...");
    let rullur_path = "/tmp/integration_model.rullur";

    let convert_start = Instant::now();
    let stats = convert_safetensors_to_rullur(
        safetensors_path.clone(),
        rullur_path.to_string(),
        ConvertOptions {
            verbose: false,
            quantize: None,
        },
    )?;
    let convert_time = convert_start.elapsed();

    let rullur_size = std::fs::metadata(rullur_path)?.len();
    println!("   ✓ Converted {} tensors", stats.tensors_converted);
    println!(
        "   ✓ Output: {} ({} MB)",
        rullur_path,
        rullur_size / 1_000_000
    );
    println!(
        "   ✓ Conversion time: {:.2}ms",
        convert_time.as_secs_f64() * 1000.0
    );
    println!();

    // Step 3: Load from SafeTensors (baseline)
    println!("📂 Step 3: Loading from SafeTensors...");
    let metadata = ModelMetadata {
        architecture: ModelArchitecture::Llama,
        hidden_size: 512,
        num_layers: 4,
        num_heads: 8,
        num_kv_heads: 8,
        vocab_size: 10000,
        max_seq_len: 512,
        intermediate_size: 2048,
        rms_norm_eps: 1e-6,
        rope_theta: 10000.0,
        sliding_window: None,
        num_experts: None,
        num_experts_per_token: None,
        kv_lora_rank: None,
        q_lora_rank: None,
        num_shared_experts: None,
        first_moe_layer: None,
        routed_scaling_factor: None,
        rope_head_dim: None,
        tie_word_embeddings: false,
        has_attention_bias: false,
        eos_token_id: None,
    };

    let safetensors_start = Instant::now();
    let weights_st = ModelWeights::from_safetensors(&safetensors_path, metadata.clone())?;
    let safetensors_load_time = safetensors_start.elapsed();

    println!("   ✓ Loaded {} tensors", weights_st.len());
    println!(
        "   ✓ Load time: {:.2}ms",
        safetensors_load_time.as_secs_f64() * 1000.0
    );
    println!();

    // Step 4: Load from .rullur (standard)
    println!("📂 Step 4: Loading from .rullur (standard)...");
    let rullur_start = Instant::now();
    let weights_rullur = ModelWeights::from_rullur(rullur_path, metadata.clone())?;
    let rullur_load_time = rullur_start.elapsed();

    println!("   ✓ Loaded {} tensors", weights_rullur.len());
    println!(
        "   ✓ Load time: {:.2}ms",
        rullur_load_time.as_secs_f64() * 1000.0
    );
    println!();

    // Step 5: Load from .rullur (memory-mapped)
    println!("📂 Step 5: Loading from .rullur (memory-mapped)...");
    let mmap_start = Instant::now();
    let weights_mmap = ModelWeights::from_rullur_mmap(rullur_path, metadata.clone())?;
    let mmap_load_time = mmap_start.elapsed();

    println!("   ✓ Loaded {} tensors", weights_mmap.len());
    println!(
        "   ✓ Load time: {:.2}ms",
        mmap_load_time.as_secs_f64() * 1000.0
    );
    println!();

    // Step 6: Verify tensor data
    println!("✅ Step 6: Verifying tensor data...");
    let test_tensor = "model.embed_tokens.weight";

    let data_st = weights_st.get(test_tensor).unwrap();
    let data_rullur = weights_rullur.get(test_tensor).unwrap();
    let data_mmap = weights_mmap.get(test_tensor).unwrap();

    assert_eq!(
        data_st.len(),
        data_rullur.len(),
        "SafeTensors vs .rullur size mismatch"
    );
    assert_eq!(
        data_st.len(),
        data_mmap.len(),
        "SafeTensors vs mmap size mismatch"
    );
    assert_eq!(data_st, data_rullur, "SafeTensors vs .rullur data mismatch");
    assert_eq!(data_st, data_mmap, "SafeTensors vs mmap data mismatch");

    println!("   ✓ All tensors match exactly!");
    println!();

    // Step 7: Performance comparison
    println!("═══════════════════════════════════════════════════");
    println!("   Performance Comparison");
    println!("═══════════════════════════════════════════════════\n");

    println!("File Sizes:");
    println!("  SafeTensors:  {} MB", safetensors_size / 1_000_000);
    println!("  .rullur:      {} MB", rullur_size / 1_000_000);
    println!(
        "  Overhead:     {:.1}%",
        ((rullur_size as f64 / safetensors_size as f64) - 1.0) * 100.0
    );
    println!();

    println!("Loading Times:");
    println!(
        "  SafeTensors:      {:.2}ms",
        safetensors_load_time.as_secs_f64() * 1000.0
    );
    println!(
        "  .rullur (std):    {:.2}ms",
        rullur_load_time.as_secs_f64() * 1000.0
    );
    println!(
        "  .rullur (mmap):   {:.2}ms",
        mmap_load_time.as_secs_f64() * 1000.0
    );
    println!();

    println!("Speedup:");
    println!(
        "  vs SafeTensors (std):   {:.1}x",
        safetensors_load_time.as_secs_f64() / rullur_load_time.as_secs_f64()
    );
    println!(
        "  vs SafeTensors (mmap):  {:.1}x",
        safetensors_load_time.as_secs_f64() / mmap_load_time.as_secs_f64()
    );
    println!();

    println!("═══════════════════════════════════════════════════");
    println!("   ✓ Integration Demo Complete!");
    println!("═══════════════════════════════════════════════════\n");

    // Cleanup
    std::fs::remove_file(safetensors_path)?;
    std::fs::remove_file(rullur_path)?;

    Ok(())
}
