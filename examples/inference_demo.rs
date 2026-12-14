//! Practical Llama-2 inference demonstration
//!
//! This example shows a complete working inference pipeline:
//! - Loading model weights from SafeTensors
//! - Building the compute graph
//! - Running single-token forward pass
//! - Measuring performance
//!
//! ## Usage
//!
//! ```bash
//! # With Llama-2 weights
//! cargo run --release --example inference_demo /path/to/model.safetensors
//!
//! # Demo mode (no weights)
//! cargo run --release --example inference_demo
//! ```

use rullur_core::{DataType, TensorShape};
use rullur_cpu::CpuBackend;
use rullur_decomposer::{GraphBuilder, LlamaModel};
use rullur_executor::{InferenceSession, WeightLoader};
use rullur_model_loader::{ModelMetadata, ModelWeights};
use std::env;
use std::sync::Arc;
use std::time::Instant;

fn main() {
    println!("╔═══════════════════════════════════════════════╗");
    println!("║     Rullur LLM Inference Demo                ║");
    println!("║     Practical Llama-2 Inference Example      ║");
    println!("╚═══════════════════════════════════════════════╝\n");

    // Parse arguments
    let args: Vec<String> = env::args().collect();
    let weights_path = if args.len() >= 2 {
        Some(args[1].clone())
    } else {
        None
    };

    // Determine configuration based on available weights
    let (metadata, has_weights) = if weights_path.is_some() {
        println!("🔧 Configuration: Llama-2-7B (full model)\n");
        (ModelMetadata::llama2_7b(), true)
    } else {
        println!("🔧 Configuration: Demo model (2 layers, 256 hidden)\n");
        (
            ModelMetadata {
                architecture: rullur_model_loader::ModelArchitecture::Llama,
                hidden_size: 256,
                num_layers: 2,
                num_heads: 4,
                num_kv_heads: 4,
                intermediate_size: 512,
                vocab_size: 1000,
                max_seq_len: 128,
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
            },
            false,
        )
    };

    print_model_info(&metadata);

    // Load weights if path provided
    let weights = if let Some(ref path) = weights_path {
        println!("📦 Loading weights...");
        let start = Instant::now();

        match ModelWeights::from_safetensors(path, metadata.clone()) {
            Ok(w) => {
                println!(
                    "   ✓ Loaded {} tensors in {:.2?}\n",
                    w.len(),
                    start.elapsed()
                );
                Some(w)
            }
            Err(e) => {
                eprintln!("   ✗ Failed to load weights: {}", e);
                eprintln!("   Continuing with demo weights\n");
                None
            }
        }
    } else {
        println!("ℹ️  No weights provided - using demo mode\n");
        None
    };

    // Build compute graph
    println!("🏗️  Building compute graph...");
    let start = Instant::now();

    let (session, weight_count) = build_model(&metadata);

    let build_time = start.elapsed();
    println!("   ✓ Graph built in {:.2?}", build_time);
    println!("   Operations:    {}", session.graph().num_ops());
    println!("   Weight slots:  {}", weight_count);
    println!(
        "   FLOPs/token:   {:.2} M\n",
        session.graph().total_flops() as f64 / 1e6
    );

    // Load weights into session
    println!("⚙️  Loading weights into session...");
    let loader = WeightLoader::new(metadata.clone());

    let load_stats = if let Some(ref actual_weights) = weights {
        // Load actual weights
        match loader.load_into_session(&session, actual_weights) {
            Ok(stats) => {
                println!("   ✓ {}", stats.format());
                if stats.missing > 0 {
                    println!("   ⚠ {} weights missing", stats.missing);
                }
                if stats.errors > 0 {
                    println!("   ⚠ {} weights had errors", stats.errors);
                }
                Some(stats)
            }
            Err(e) => {
                eprintln!("   ✗ Failed to load weights: {}", e);
                None
            }
        }
    } else {
        // Load dummy weights
        match loader.create_dummy_weights(&session) {
            Ok(stats) => {
                println!("   ✓ Loaded dummy weights");
                println!("   {} weight slots filled\n", stats.loaded);
                Some(stats)
            }
            Err(e) => {
                eprintln!("   ✗ Failed to create dummy weights: {}", e);
                None
            }
        }
    };

    if load_stats.is_none() {
        println!("\n⚠️  Could not load weights, skipping inference");
        return;
    }

    // Check if we have actual weights or dummy weights
    let can_run_inference = has_weights && weights.is_some();

    if !can_run_inference {
        println!();
        println!("ℹ️  Skipping inference with dummy weights");
        println!("   (Dummy weights don't have correct shapes)\n");

        println!("✅ Model setup complete!\n");

        // Show next steps
        println!("💡 To run actual inference:\n");
        println!("   1. Download weights:");
        println!("      huggingface-cli download meta-llama/Llama-2-7b-hf \\");
        println!("        --include '*.safetensors' --local-dir ./llama-2-7b\n");
        println!("   2. Run inference:");
        println!("      cargo run --release --example inference_demo \\");
        println!("        ./llama-2-7b/model.safetensors\n");
        println!("═══════════════════════════════════════════════");
        return;
    }

    println!();

    // Run inference benchmark
    println!("🚀 Running inference benchmark...\n");

    // Prepare input (single token)
    let token_id: f32 = 1.0; // BOS token
    let token_bytes = token_id.to_le_bytes().to_vec();

    // Warmup runs
    print!("   Warmup: ");
    for i in 0..3 {
        session.set_input(0, &token_bytes).unwrap();
        session.run().unwrap();
        print!(".");
        if i == 2 {
            println!(" done");
        }
    }

    // Timed runs
    let num_runs = 10;
    let mut times = Vec::new();

    println!("   Running {} inference passes...", num_runs);

    for _ in 0..num_runs {
        session.set_input(0, &token_bytes).unwrap();

        let start = Instant::now();
        session.run().unwrap();
        let elapsed = start.elapsed();

        times.push(elapsed);
    }

    // Calculate statistics
    let total_time: std::time::Duration = times.iter().sum();
    let avg_time = total_time / num_runs as u32;
    let min_time = times.iter().min().unwrap();
    let max_time = times.iter().max().unwrap();

    println!("\n📊 Performance Results:");
    println!("   Average:  {:>8.2?}", avg_time);
    println!("   Min:      {:>8.2?}", min_time);
    println!("   Max:      {:>8.2?}", max_time);
    println!("   Total:    {:>8.2?} ({} runs)", total_time, num_runs);

    // Calculate throughput
    let tokens_per_sec = 1.0 / avg_time.as_secs_f64();
    let flops = session.graph().total_flops() as f64;
    let gflops = (flops * tokens_per_sec) / 1e9;

    println!("\n   Throughput:   {:.2} tokens/sec", tokens_per_sec);
    println!("   GFLOPS:       {:.2}", gflops);

    println!("\n✅ Inference demo complete!\n");

    // Show next steps
    if !has_weights {
        println!("💡 To run with actual Llama-2 weights:\n");
        println!("   1. Download weights:");
        println!("      huggingface-cli download meta-llama/Llama-2-7b-hf \\");
        println!("        --include '*.safetensors' --local-dir ./llama-2-7b\n");
        println!("   2. Run inference:");
        println!("      cargo run --release --example inference_demo \\");
        println!("        ./llama-2-7b/model.safetensors\n");
    }

    println!("═══════════════════════════════════════════════");
}

fn print_model_info(metadata: &ModelMetadata) {
    println!("📋 Model Information:");
    println!("   Architecture:    {:?}", metadata.architecture);
    println!("   Layers:          {}", metadata.num_layers);
    println!("   Hidden size:     {}", metadata.hidden_size);
    println!("   Intermediate:    {}", metadata.intermediate_size);
    println!("   Attention heads: {}", metadata.num_heads);
    println!("   KV heads:        {}", metadata.num_kv_heads);
    println!("   Vocab size:      {}", metadata.vocab_size);
    println!("   Max seq length:  {}", metadata.max_seq_len);
    println!();
}

fn build_model(metadata: &ModelMetadata) -> (Arc<InferenceSession>, usize) {
    let batch_size = 1;
    let seq_len = 1;

    let mut builder = GraphBuilder::new();
    let model = LlamaModel::new(metadata.clone());

    // Allocate weights
    let model_weights = model.allocate_weights(&mut builder);
    let weight_count = model.get_weight_tensor_ids(&model_weights).len();

    // Create token ID input
    let token_id_shape = TensorShape::new(vec![batch_size, seq_len], DataType::F32);
    let token_id_input = builder.alloc_tensor(token_id_shape.clone());

    let position_ids = builder.alloc_tensor(token_id_shape);

    // Decompose model
    let logits = model
        .decompose_model(
            &mut builder,
            token_id_input,
            position_ids,
            &model_weights,
            batch_size,
            seq_len,
        )
        .expect("Failed to decompose model");

    // Mark inputs/outputs
    let mut input_ids = vec![token_id_input, position_ids];
    input_ids.extend(model.get_weight_tensor_ids(&model_weights));
    builder.mark_inputs(input_ids);
    builder.mark_outputs(vec![logits]);

    // Build graph
    let graph = builder.build().expect("Failed to build graph");

    // Create session
    let backend = Arc::new(CpuBackend::new());
    let session = InferenceSession::new(backend, graph).expect("Failed to create session");

    (Arc::new(session), weight_count)
}
