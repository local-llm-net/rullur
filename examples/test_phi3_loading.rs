//! Test weight loading with Phi-3 Mini
//!
//! Run with: cargo run --release --example test_phi3_loading

use rullur_model_loader::{ModelMetadata, ModelWeights, PhiWeightNames};
use std::path::Path;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Initialize tracing
    tracing_subscriber::fmt::init();

    println!("=== Phi-3 Mini Weight Loading Test ===\n");

    // Use Phi-3 Mini preset
    let metadata = ModelMetadata::phi3_mini();

    println!("Model configuration:");
    println!("  Architecture: {:?}", metadata.architecture);
    println!("  Layers: {}", metadata.num_layers);
    println!("  Hidden size: {}", metadata.hidden_size);
    println!("  Intermediate size: {}", metadata.intermediate_size);
    println!(
        "  Heads: {} (KV heads: {})",
        metadata.num_heads, metadata.num_kv_heads
    );
    println!("  Vocab size: {}", metadata.vocab_size);
    println!("  Sliding window: {:?}", metadata.sliding_window);
    println!();

    let weights_dir = Path::new("models/phi3-mini");

    if !weights_dir.exists() {
        eprintln!("Error: Phi-3 weights not found at {:?}", weights_dir);
        eprintln!("Run: uvx --from huggingface_hub hf download microsoft/Phi-3-mini-4k-instruct --include '*.safetensors' --include '*.json' --local-dir ./models/phi3-mini");
        return Ok(());
    }

    println!("Loading weights from {:?}...", weights_dir);
    let start = std::time::Instant::now();

    let weights = ModelWeights::from_safetensors_dir(weights_dir, metadata.clone())?;

    println!(
        "Loaded {} tensors in {:.2?}\n",
        weights.len(),
        start.elapsed()
    );

    // Check expected weight names (using fused format)
    let weight_names = PhiWeightNames::new(metadata.num_layers);
    let all_names = weight_names.all_names();

    println!(
        "Expected {} weights (fused format), got {} weights",
        all_names.len(),
        weights.len()
    );

    // Verify each expected weight exists
    let mut found = 0;
    let mut missing = Vec::new();

    for name in &all_names {
        if weights.get(name).is_some() {
            found += 1;
        } else {
            missing.push(*name);
        }
    }

    println!("Found {}/{} expected weights\n", found, all_names.len());

    if !missing.is_empty() {
        println!("Missing weights:");
        for name in missing.iter().take(10) {
            println!("  - {}", name);
        }
        if missing.len() > 10 {
            println!("  ... and {} more", missing.len() - 10);
        }
    }

    // Check Phi-3 specific weights (fused QKV and gate_up)
    println!("\nSample weight sizes (F32 after conversion):");
    let samples = [
        (
            "model.embed_tokens.weight",
            metadata.vocab_size * metadata.hidden_size,
        ),
        (
            "model.layers.0.self_attn.qkv_proj.weight",
            3 * metadata.hidden_size * metadata.hidden_size,
        ),
        (
            "model.layers.0.self_attn.o_proj.weight",
            metadata.hidden_size * metadata.hidden_size,
        ),
        (
            "model.layers.0.mlp.gate_up_proj.weight",
            2 * metadata.intermediate_size * metadata.hidden_size,
        ),
        (
            "model.layers.0.mlp.down_proj.weight",
            metadata.hidden_size * metadata.intermediate_size,
        ),
        (
            "model.layers.0.input_layernorm.weight",
            metadata.hidden_size,
        ),
        ("model.norm.weight", metadata.hidden_size),
        ("lm_head.weight", metadata.vocab_size * metadata.hidden_size),
    ];

    let mut all_shapes_match = true;
    for (name, expected_elements) in samples {
        if let Some(data) = weights.get(name) {
            let num_elements = data.len() / 4; // F32 = 4 bytes
            let status = if num_elements == expected_elements {
                "OK"
            } else {
                "MISMATCH"
            };
            if num_elements != expected_elements {
                all_shapes_match = false;
            }
            println!(
                "  {}: {} elements (expected {}) [{}]",
                name, num_elements, expected_elements, status
            );
        } else {
            println!("  {}: NOT FOUND", name);
            all_shapes_match = false;
        }
    }

    // Verify BF16 -> F32 conversion worked
    if let Some(embed_data) = weights.get("model.embed_tokens.weight") {
        let expected_elements = metadata.vocab_size * metadata.hidden_size;
        let actual_elements = embed_data.len() / 4;

        println!("\nEmbed tokens validation:");
        println!(
            "  Expected: {} elements ({} f32 bytes)",
            expected_elements,
            expected_elements * 4
        );
        println!(
            "  Actual:   {} elements ({} bytes)",
            actual_elements,
            embed_data.len()
        );

        if actual_elements == expected_elements {
            println!("  BF16 -> F32 conversion successful!");
        } else {
            println!("  Size mismatch!");
        }
    }

    // Summary
    println!("\n=== Summary ===");
    if found == all_names.len() && all_shapes_match {
        println!("All {} weights loaded and validated successfully!", found);
        println!("Phi-3 Mini support is working correctly.");
    } else {
        println!("Some weights missing or shape mismatch. Check output above.");
    }

    println!("\n=== Test Complete ===");
    Ok(())
}
