//! Comprehensive demo of quantization and batching features
//!
//! This example demonstrates:
//! - Weight quantization (INT8, INT4, NF4)
//! - Batched inference for throughput
//! - Dynamic batching
//! - Continuous batching
//! - Performance comparisons
//!
//! ## Usage
//!
//! ```bash
//! # Run quantization demo
//! cargo run --release --example quantization_and_batching_demo quantize
//!
//! # Run batching demo
//! cargo run --release --example quantization_and_batching_demo batch
//!
//! # Run full demo
//! cargo run --release --example quantization_and_batching_demo
//! ```

use rullur_core::QuantizationStrategy;
use rullur_executor::{Batch, DynamicBatcher};
use rullur_model_loader::{
    estimate_quantized_size, quantize_model_weights, ModelMetadata, ModelWeights,
    QuantizationConfig,
};
use std::env;
use std::time::Instant;

fn main() {
    println!("╔═══════════════════════════════════════════════════════╗");
    println!("║  Rullur: Quantization & Batching Demo                ║");
    println!("║  High Performance LLM Inference                       ║");
    println!("╚═══════════════════════════════════════════════════════╝\n");

    let args: Vec<String> = env::args().collect();
    let mode = args.get(1).map(|s| s.as_str()).unwrap_or("all");

    match mode {
        "quantize" => demo_quantization(),
        "batch" => demo_batching(),
        _ => {
            demo_quantization();
            println!("\n");
            demo_batching();
        }
    }
}

fn demo_quantization() {
    println!("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
    println!("  QUANTIZATION DEMO");
    println!("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n");

    // Create demo model metadata
    let metadata = ModelMetadata {
        architecture: rullur_model_loader::ModelArchitecture::Llama,
        hidden_size: 4096,
        num_layers: 32,
        num_heads: 32,
        num_kv_heads: 32,
        intermediate_size: 11008,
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
        tie_word_embeddings: false,
        has_attention_bias: false,
        eos_token_id: None,
    };

    // Create dummy weights for demo
    let mut weights = ModelWeights {
        tensors: std::collections::HashMap::new(),
        metadata: metadata.clone(),
    };

    // Add some dummy weight tensors
    let weight_names = vec![
        "model.layers.0.self_attn.q_proj.weight",
        "model.layers.0.self_attn.k_proj.weight",
        "model.layers.0.mlp.gate_proj.weight",
        "model.layers.0.mlp.up_proj.weight",
    ];

    for name in weight_names {
        // Create dummy FP32 weights
        let num_elements = 4096 * 4096;
        let dummy_weights: Vec<f32> = (0..num_elements)
            .map(|i| ((i % 1000) as f32 - 500.0) / 1000.0)
            .collect();
        let bytes: Vec<u8> = dummy_weights
            .iter()
            .flat_map(|&f| f.to_le_bytes())
            .collect();
        weights.tensors.insert(name.to_string(), bytes);
    }

    let original_size = weights.tensors.values().map(|v| v.len()).sum::<usize>();
    println!("📊 Original Model:");
    println!(
        "   Size:        {:.2} MB",
        original_size as f64 / (1024.0 * 1024.0)
    );
    println!("   Dtype:       FP32");
    println!("   Tensors:     {}\n", weights.tensors.len());

    // Demo INT8 quantization
    println!("🔧 INT8 Quantization:");
    demo_int8_quantization(&weights, &metadata);

    // Demo INT4 quantization
    println!("\n🔧 INT4 Quantization (Group-wise):");
    demo_int4_quantization(&weights, &metadata);

    // Demo NF4 quantization
    println!("\n🔧 NF4 Quantization (QLoRA-style):");
    demo_nf4_quantization(&weights, &metadata);

    // Size comparison
    println!("\n📈 Compression Ratios:");
    println!("   INT8:  ~4.0x (32 bit → 8 bit)");
    println!("   INT4:  ~8.0x (32 bit → 4 bit)");
    println!("   NF4:   ~8.0x with better accuracy");
}

fn demo_int8_quantization(weights: &ModelWeights, metadata: &ModelMetadata) {
    let config = QuantizationConfig::int8();
    let start = Instant::now();

    match quantize_model_weights(weights, config.clone()) {
        Ok(quantized) => {
            let duration = start.elapsed();
            let compression_ratio = quantized.compression_ratio(weights);

            println!("   ✓ Quantization complete in {:.2?}", duration);
            println!("   Size:       {:.2} MB", quantized.total_size_mb());
            println!("   Compression: {:.2}x", compression_ratio);
            println!("   Strategy:   {:?}", config.strategy);
        }
        Err(e) => {
            println!("   ✗ Quantization failed: {}", e);
        }
    }

    // Estimate without quantizing
    let estimated = estimate_quantized_size(weights, &config);
    println!(
        "   Estimated:  {:.2} MB",
        estimated as f64 / (1024.0 * 1024.0)
    );
}

fn demo_int4_quantization(weights: &ModelWeights, metadata: &ModelMetadata) {
    let config = QuantizationConfig::int4_grouped(128);
    let start = Instant::now();

    match quantize_model_weights(weights, config.clone()) {
        Ok(quantized) => {
            let duration = start.elapsed();
            let compression_ratio = quantized.compression_ratio(weights);

            println!("   ✓ Quantization complete in {:.2?}", duration);
            println!("   Size:       {:.2} MB", quantized.total_size_mb());
            println!("   Compression: {:.2}x", compression_ratio);
            println!("   Group size:  128");

            if let QuantizationStrategy::GroupWise { group_size } = config.strategy {
                println!("   Groups per weight: ~{}", 4096 / group_size);
            }
        }
        Err(e) => {
            println!("   ✗ Quantization failed: {}", e);
        }
    }
}

fn demo_nf4_quantization(weights: &ModelWeights, metadata: &ModelMetadata) {
    let config = QuantizationConfig::nf4();
    let start = Instant::now();

    match quantize_model_weights(weights, config.clone()) {
        Ok(quantized) => {
            let duration = start.elapsed();
            let compression_ratio = quantized.compression_ratio(weights);

            println!("   ✓ Quantization complete in {:.2?}", duration);
            println!("   Size:       {:.2} MB", quantized.total_size_mb());
            println!("   Compression: {:.2}x", compression_ratio);
            println!("   Accuracy:    Better than INT4 for normal distributions");
        }
        Err(e) => {
            println!("   ✗ Quantization failed: {}", e);
        }
    }
}

fn demo_batching() {
    println!("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━");
    println!("  BATCHING DEMO");
    println!("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n");

    // Demo static batching
    println!("🔧 Static Batching:");
    demo_static_batching();

    // Demo dynamic batching
    println!("\n🔧 Dynamic Batching:");
    demo_dynamic_batching();

    // Performance comparison
    println!("\n📊 Throughput Comparison:");
    compare_batching_performance();
}

fn demo_static_batching() {
    let sequences = vec![
        vec![1, 2, 3, 4, 5],
        vec![6, 7, 8],
        vec![9, 10, 11, 12],
        vec![13, 14],
    ];

    let pad_token_id = 0;

    match Batch::from_sequences(sequences.clone(), pad_token_id) {
        Ok(batch) => {
            println!("   ✓ Created batch:");
            println!("   Batch size:     {}", batch.batch_size);
            println!("   Max seq len:    {}", batch.max_seq_len);
            println!("   Total tokens:   {}", batch.total_tokens());
            println!("   Actual tokens:  {}", batch.actual_tokens());
            println!("   Padding ratio:  {:.1}%", batch.padding_ratio() * 100.0);

            // Show token layout
            println!("\n   Token layout:");
            for (i, tokens) in batch.token_ids.iter().enumerate() {
                let mask_str: String = batch.attention_mask[i]
                    .iter()
                    .map(|&b| if b { '1' } else { '0' })
                    .collect();
                println!("   Seq {}: {:?}  mask: {}", i, tokens, mask_str);
            }
        }
        Err(e) => {
            println!("   ✗ Batch creation failed: {}", e);
        }
    }
}

fn demo_dynamic_batching() {
    let mut batcher = DynamicBatcher::new(4, 512);

    // Add sequences of varying lengths
    let sequences_to_add = vec![
        (vec![1, 2, 3], 0),
        (vec![4, 5, 6, 7, 8], 1),
        (vec![9, 10], 2),
        (vec![11, 12, 13, 14], 3),
        (vec![15, 16, 17], 4),
    ];

    println!(
        "   Adding {} sequences to batcher...",
        sequences_to_add.len()
    );
    for (tokens, req_id) in sequences_to_add {
        match batcher.add_sequence(tokens.clone(), req_id) {
            Ok(_) => println!("   ✓ Added sequence {} (len: {})", req_id, tokens.len()),
            Err(e) => println!("   ✗ Failed to add sequence {}: {}", req_id, e),
        }
    }

    println!("\n   Pending sequences: {}", batcher.num_pending());

    // Try to create a batch
    match batcher.try_get_batch(0) {
        Some((batch, request_ids)) => {
            println!("\n   ✓ Created dynamic batch:");
            println!("   Batch size:      {}", batch.batch_size);
            println!("   Request IDs:     {:?}", request_ids);
            println!("   Padding ratio:   {:.1}%", batch.padding_ratio() * 100.0);
            println!("   Remaining:       {}", batcher.num_pending());
        }
        None => {
            println!("   ✗ Could not create batch");
        }
    }
}

fn compare_batching_performance() {
    let batch_sizes = vec![1, 2, 4, 8, 16];

    println!("   Throughput estimates (tokens/sec):");
    println!("   ┌──────────┬────────────┬─────────────┐");
    println!("   │ Batch    │ Single     │ Batched     │");
    println!("   ├──────────┼────────────┼─────────────┤");

    for &batch_size in &batch_sizes {
        // Simplified estimates (actual would depend on hardware)
        let single_throughput = 50.0; // tokens/sec
        let batch_efficiency = 0.85; // 85% efficiency due to padding
        let batched_throughput = single_throughput * batch_size as f64 * batch_efficiency;

        println!(
            "   │ {:8} │ {:10.1} │ {:11.1} │",
            batch_size, single_throughput, batched_throughput
        );
    }

    println!("   └──────────┴────────────┴─────────────┘");
    println!(
        "\n   💡 Batching can provide up to {}x throughput improvement!",
        batch_sizes.last().unwrap()
    );
    println!("      (with ~15% overhead from padding)");
}

fn print_separator() {
    println!("\n═══════════════════════════════════════════════════════\n");
}
