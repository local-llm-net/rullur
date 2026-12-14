//! Test weight loading with TinyLlama
//!
//! Run with: cargo run --release --example test_weight_loading

use rullur_model_loader::{LlamaWeightNames, ModelArchitecture, ModelMetadata, ModelWeights};
use std::path::Path;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    // Initialize tracing
    tracing_subscriber::fmt::init();

    println!("=== TinyLlama Weight Loading Test ===\n");

    // TinyLlama parameters
    let metadata = ModelMetadata {
        architecture: ModelArchitecture::Llama,
        num_layers: 22,
        hidden_size: 2048,
        intermediate_size: 5632,
        num_heads: 32,
        num_kv_heads: 4,
        vocab_size: 32000,
        max_seq_len: 2048,
        rope_theta: 10000.0,
        rms_norm_eps: 1e-5,
        sliding_window: None,
        num_experts: None,
        num_experts_per_token: None,
        kv_lora_rank: None,
        q_lora_rank: None,
        num_shared_experts: None,
        first_moe_layer: None,
        routed_scaling_factor: None,
        rope_head_dim: None,
        tie_word_embeddings: true,
        has_attention_bias: false,
        eos_token_id: None,
    };

    let weights_path = Path::new("models/tinyllama/model.safetensors");

    if !weights_path.exists() {
        eprintln!("Error: TinyLlama weights not found at {:?}", weights_path);
        eprintln!("Run: uvx --from huggingface_hub hf download TinyLlama/TinyLlama-1.1B-Chat-v1.0 --include '*.safetensors' --include '*.json' --local-dir ./models/tinyllama");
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

    // Check expected weight names
    let weight_names = LlamaWeightNames::new(metadata.num_layers, metadata.tie_word_embeddings);
    let all_names = weight_names.all_names();

    println!(
        "Expected {} weights, got {} weights",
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

    // Check a few specific weights
    println!("\nSample weight sizes (F32 after conversion):");
    let samples = [
        "model.embed_tokens.weight",
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.mlp.gate_proj.weight",
        "model.norm.weight",
        "lm_head.weight",
    ];

    for name in samples {
        if let Some(data) = weights.get(name) {
            let num_elements = data.len() / 4; // F32 = 4 bytes
            println!(
                "  {}: {} bytes ({} f32 elements)",
                name,
                data.len(),
                num_elements
            );
        } else {
            println!("  {}: NOT FOUND", name);
        }
    }

    // Verify conversion worked (BF16 -> F32 doubles the size)
    // Original BF16: 2 bytes per element
    // After F32 conversion: 4 bytes per element
    if let Some(embed_data) = weights.get("model.embed_tokens.weight") {
        let expected_elements = 32000 * 2048; // vocab_size * hidden_size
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
            println!("  ✓ BF16 -> F32 conversion successful!");
        } else {
            println!("  ✗ Size mismatch!");
        }
    }

    println!("\n=== Test Complete ===");
    Ok(())
}
