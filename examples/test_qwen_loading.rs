//! Test weight loading with Qwen 2.5 0.5B
//!
//! Run with: cargo run --release --example test_qwen_loading

use rullur_model_loader::{ModelMetadata, ModelWeights, QwenWeightNames};
use std::path::Path;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Initialize tracing
    tracing_subscriber::fmt::init();

    println!("=== Qwen 2.5 0.5B Weight Loading Test ===\n");

    // Use Qwen2.5-0.5B preset
    let metadata = ModelMetadata::qwen2_5_0_5b();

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
    println!("  RoPE theta: {} (extended)", metadata.rope_theta);
    println!("  Uses GQA: {}", metadata.uses_gqa());
    println!();

    let weights_path = Path::new("models/qwen2.5-0.5b/model.safetensors");

    if !weights_path.exists() {
        eprintln!("Error: Qwen weights not found at {:?}", weights_path);
        eprintln!("Run: uvx --from huggingface_hub hf download Qwen/Qwen2.5-0.5B-Instruct --include '*.safetensors' --include '*.json' --local-dir ./models/qwen2.5-0.5b");
        return Ok(());
    }

    println!("Loading weights from {:?}...", weights_path);
    let start = std::time::Instant::now();

    let weights = ModelWeights::from_safetensors(weights_path, metadata.clone())?;

    println!(
        "Loaded {} tensors in {:.2?}\n",
        weights.len(),
        start.elapsed()
    );

    // Check expected weight names (no attention biases for Qwen2.5-0.5B)
    let weight_names =
        QwenWeightNames::new(metadata.num_layers, false, metadata.tie_word_embeddings);
    let all_weight_names = weight_names.all_weight_names();

    println!(
        "Expected {} weights (no bias), got {} weights",
        all_weight_names.len(),
        weights.len()
    );

    // Verify each expected weight exists
    let mut found = 0;
    let mut missing = Vec::new();

    for name in &all_weight_names {
        if weights.get(name).is_some() {
            found += 1;
        } else {
            missing.push(*name);
        }
    }

    println!(
        "Found {}/{} expected weights\n",
        found,
        all_weight_names.len()
    );

    if !missing.is_empty() {
        println!("Missing weights:");
        for name in missing.iter().take(10) {
            println!("  - {}", name);
        }
        if missing.len() > 10 {
            println!("  ... and {} more", missing.len() - 10);
        }
    }

    // Calculate expected sizes
    let hidden = metadata.hidden_size;
    let intermediate = metadata.intermediate_size;
    let kv_hidden = metadata.num_kv_heads * (hidden / metadata.num_heads);

    // Check Qwen specific weights
    println!("\nSample weight sizes (F32 after conversion):");
    let samples = [
        ("model.embed_tokens.weight", metadata.vocab_size * hidden),
        ("model.layers.0.self_attn.q_proj.weight", hidden * hidden),
        ("model.layers.0.self_attn.k_proj.weight", hidden * kv_hidden),
        ("model.layers.0.self_attn.v_proj.weight", hidden * kv_hidden),
        ("model.layers.0.self_attn.o_proj.weight", hidden * hidden),
        ("model.layers.0.mlp.gate_proj.weight", hidden * intermediate),
        ("model.layers.0.mlp.up_proj.weight", hidden * intermediate),
        ("model.layers.0.mlp.down_proj.weight", intermediate * hidden),
        ("model.layers.0.input_layernorm.weight", hidden),
        ("model.norm.weight", hidden),
        // Note: lm_head.weight is tied to embed_tokens for this model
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

    // Check if lm_head exists (for tied weights model, it might not exist separately)
    println!("\nWeight tying check:");
    if weights.get("lm_head.weight").is_some() {
        println!("  lm_head.weight: Present (separate weights)");
    } else {
        println!("  lm_head.weight: NOT FOUND (tied to embed_tokens - expected!)");
    }

    // Verify BF16 -> F32 conversion worked
    if let Some(embed_data) = weights.get("model.embed_tokens.weight") {
        let expected_elements = metadata.vocab_size * hidden;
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
    // Account for missing lm_head.weight (tied to embed_tokens)
    let expected_count = all_weight_names.len() - 1; // -1 for tied lm_head
    println!("\n=== Summary ===");
    if found >= expected_count && all_shapes_match {
        println!("All {} weights loaded and validated successfully!", found);
        println!("Qwen 2.5 0.5B support is working correctly.");
        println!(
            "  - GQA ratio: {}:{}",
            metadata.num_heads / metadata.num_kv_heads,
            1
        );
        println!("  - Extended RoPE theta: {}", metadata.rope_theta);
        println!("  - Weight tying: lm_head tied to embed_tokens");
    } else {
        println!("Some weights missing or shape mismatch. Check output above.");
    }

    println!("\n=== Test Complete ===");
    Ok(())
}
