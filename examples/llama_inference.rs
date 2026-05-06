//! Llama-2 inference example
//!
//! This example demonstrates end-to-end Llama-2 inference with actual weights.
//!
//! ## Usage
//!
//! 1. Download Llama-2-7B weights in SafeTensors format
//! 2. Run: `cargo run --example llama_inference -- /path/to/model.safetensors`
//!
//! ## Getting Llama-2 weights
//!
//! ```bash
//! # From HuggingFace (requires token)
//! huggingface-cli download meta-llama/Llama-2-7b-hf --include "*.safetensors" --local-dir ./llama-2-7b
//! ```

use rullur_core::{DataType, TensorShape};
use rullur_cpu::CpuBackend;
use rullur_decomposer::llama::TransformerLayerWeights;
use rullur_decomposer::{GraphBuilder, LlamaDecomposer};
use rullur_executor::InferenceSession;
use rullur_model_loader::{LayerWeightMap, ModelMetadata, ModelWeights};
use std::env;
use std::sync::Arc;
use std::time::Instant;

fn main() {
    println!("Rullur Llama-2 Inference Example");
    println!("=================================\n");

    // Parse command line arguments
    let args: Vec<String> = env::args().collect();

    if args.len() < 2 {
        eprintln!("Usage: {} <path-to-model.safetensors>", args[0]);
        eprintln!("\nTo get Llama-2-7B weights:");
        eprintln!("  huggingface-cli download meta-llama/Llama-2-7b-hf --include '*.safetensors' --local-dir ./llama-2-7b");
        eprintln!("\nFor this demo, you can also test without weights by running:");
        eprintln!("  cargo test --package rullur-executor --test integration_test");
        std::process::exit(1);
    }

    let model_path = &args[1];
    println!("Loading model from: {}", model_path);

    // Load model metadata
    let metadata = ModelMetadata::llama2_7b();
    println!("Model: Llama-2-7B");
    println!("  Layers: {}", metadata.num_layers);
    println!("  Hidden size: {}", metadata.hidden_size);
    println!("  Intermediate size: {}", metadata.intermediate_size);
    println!("  Attention heads: {}", metadata.num_heads);
    println!("  KV heads: {}", metadata.num_kv_heads);
    println!("  Vocab size: {}", metadata.vocab_size);
    println!();

    // Load weights
    println!("Loading weights from SafeTensors...");
    let start = Instant::now();

    let weights = match ModelWeights::from_safetensors(model_path, metadata.clone()) {
        Ok(w) => w,
        Err(e) => {
            eprintln!("Error loading weights: {}", e);
            eprintln!("\nMake sure you have:");
            eprintln!("1. Downloaded Llama-2-7B weights");
            eprintln!("2. Converted them to SafeTensors format (HuggingFace models are already in this format)");
            std::process::exit(1);
        }
    };

    println!(
        "Loaded {} tensors in {:.2?}",
        weights.len(),
        start.elapsed()
    );
    println!();

    // List some weight names to verify
    println!("Sample weight names:");
    for (i, name) in weights.names().iter().take(10).enumerate() {
        println!("  {}: {}", i + 1, name);
    }
    println!("  ... ({} more)", weights.len() - 10);
    println!();

    // Build a single-layer inference graph for demo
    println!("Building compute graph for single transformer layer...");
    let start = Instant::now();

    let mut builder = GraphBuilder::new();
    let decomposer = LlamaDecomposer::new(metadata.clone());

    let batch_size = 1;
    let seq_len = 1; // Single token

    // Create input tensor
    let input_shape = TensorShape::new(
        vec![batch_size, seq_len, metadata.hidden_size],
        DataType::F32,
    );
    let input_id = builder.alloc_tensor(input_shape);

    // Create weight tensors for layer 0
    let layer_map = LayerWeightMap::llama(0);

    let attn_norm_shape = TensorShape::new(vec![metadata.hidden_size], DataType::F32);
    let q_weight_shape = TensorShape::new(
        vec![metadata.hidden_size, metadata.hidden_size],
        DataType::F32,
    );
    let kv_hidden = metadata.num_kv_heads * (metadata.hidden_size / metadata.num_heads);
    let k_weight_shape = TensorShape::new(vec![metadata.hidden_size, kv_hidden], DataType::F32);
    let v_weight_shape = k_weight_shape.clone();
    let o_weight_shape = q_weight_shape.clone();
    let mlp_norm_shape = attn_norm_shape.clone();
    let gate_weight_shape = TensorShape::new(
        vec![metadata.hidden_size, metadata.intermediate_size],
        DataType::F32,
    );
    let up_weight_shape = gate_weight_shape.clone();
    let down_weight_shape = TensorShape::new(
        vec![metadata.intermediate_size, metadata.hidden_size],
        DataType::F32,
    );

    let attn_norm_weight = builder.alloc_tensor(attn_norm_shape);
    let q_weight = builder.alloc_tensor(q_weight_shape);
    let k_weight = builder.alloc_tensor(k_weight_shape);
    let v_weight = builder.alloc_tensor(v_weight_shape);
    let o_weight = builder.alloc_tensor(o_weight_shape);
    let mlp_norm_weight = builder.alloc_tensor(mlp_norm_shape);
    let gate_weight = builder.alloc_tensor(gate_weight_shape);
    let up_weight = builder.alloc_tensor(up_weight_shape);
    let down_weight = builder.alloc_tensor(down_weight_shape);

    let layer_weights = TransformerLayerWeights {
        attn_norm_weight,
        q_weight,
        k_weight,
        v_weight,
        o_weight,
        mlp_norm_weight,
        gate_weight,
        up_weight,
        down_weight,
    };

    // Decompose the layer
    let output_id = decomposer
        .decompose_transformer_layer(&mut builder, input_id, &layer_weights, batch_size, seq_len)
        .expect("Failed to decompose layer");

    builder.mark_inputs(vec![
        input_id,
        attn_norm_weight,
        q_weight,
        k_weight,
        v_weight,
        o_weight,
        mlp_norm_weight,
        gate_weight,
        up_weight,
        down_weight,
    ]);
    builder.mark_outputs(vec![output_id]);

    let graph = builder.build().expect("Failed to build graph");

    println!("Graph built in {:.2?}", start.elapsed());
    println!("  Operations: {}", graph.num_ops());
    println!(
        "  Total FLOPs: {:.2} million",
        graph.total_flops() as f64 / 1e6
    );
    println!();

    // Create CPU backend and session
    println!("Creating inference session...");
    let backend = Arc::new(CpuBackend::new());
    let session = InferenceSession::new(backend, graph).expect("Failed to create session");
    println!("Session created successfully!");
    println!();

    // Load weights into device buffers
    println!("Loading weights into device buffers...");
    let start = Instant::now();

    // Get weight data from ModelWeights
    let attn_norm_data = weights
        .get(&layer_map.attn_norm)
        .expect("attn_norm weight not found");
    let q_proj_data = weights
        .get(&layer_map.q_proj)
        .expect("q_proj weight not found");
    let k_proj_data = weights
        .get(&layer_map.k_proj)
        .expect("k_proj weight not found");
    let v_proj_data = weights
        .get(&layer_map.v_proj)
        .expect("v_proj weight not found");
    let o_proj_data = weights
        .get(&layer_map.o_proj)
        .expect("o_proj weight not found");
    let mlp_norm_data = weights
        .get(&layer_map.mlp_norm)
        .expect("mlp_norm weight not found");
    let gate_proj_data = weights
        .get(&layer_map.gate_proj)
        .expect("gate_proj weight not found");
    let up_proj_data = weights
        .get(&layer_map.up_proj)
        .expect("up_proj weight not found");
    let down_proj_data = weights
        .get(&layer_map.down_proj)
        .expect("down_proj weight not found");

    // Create a dummy input (normally would come from embeddings)
    // For demo, use zeros
    let input_size = batch_size * seq_len * metadata.hidden_size;
    let input_data = vec![0.0f32; input_size];
    let input_bytes: Vec<u8> = input_data.iter().flat_map(|&f| f.to_le_bytes()).collect();

    // Set all inputs (input + weights)
    session.set_input(0, &input_bytes).unwrap();
    session.set_input(1, attn_norm_data).unwrap();
    session.set_input(2, q_proj_data).unwrap();
    session.set_input(3, k_proj_data).unwrap();
    session.set_input(4, v_proj_data).unwrap();
    session.set_input(5, o_proj_data).unwrap();
    session.set_input(6, mlp_norm_data).unwrap();
    session.set_input(7, gate_proj_data).unwrap();
    session.set_input(8, up_proj_data).unwrap();
    session.set_input(9, down_proj_data).unwrap();

    println!("Weights loaded in {:.2?}", start.elapsed());
    println!();

    // Run inference
    println!("Running inference...");
    let start = Instant::now();
    session.run().unwrap();
    let inference_time = start.elapsed();
    println!("Inference completed in {:.2?}", inference_time);
    println!();

    // Get output
    let output_size = batch_size * seq_len * metadata.hidden_size;
    let mut output_bytes = vec![0u8; output_size * 4]; // f32 = 4 bytes
    session.get_output(0, &mut output_bytes).unwrap();

    // Convert to f32 for inspection
    let output_data: Vec<f32> = output_bytes
        .chunks_exact(4)
        .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
        .collect();

    // Show some output statistics
    let mean = output_data.iter().sum::<f32>() / output_data.len() as f32;
    let variance =
        output_data.iter().map(|&x| (x - mean).powi(2)).sum::<f32>() / output_data.len() as f32;
    let std_dev = variance.sqrt();

    println!("Output statistics:");
    println!(
        "  Shape: [{}, {}, {}]",
        batch_size, seq_len, metadata.hidden_size
    );
    println!("  Mean: {:.6}", mean);
    println!("  Std dev: {:.6}", std_dev);
    println!(
        "  First 5 values: {:?}",
        &output_data[..5.min(output_data.len())]
    );
    println!();

    println!("✓ Successfully:");
    println!("  - Loaded {} weight tensors", weights.len());
    println!(
        "  - Built compute graph with {} operations",
        session.graph().num_ops()
    );
    println!("  - Created inference session");
    println!("  - Loaded actual Llama-2-7B weights");
    println!("  - Ran single-layer inference in {:.2?}", inference_time);
    println!();
    println!("Next steps to complete full inference:");
    println!("  1. Implement embedding layer");
    println!("  2. Implement multi-layer forward pass (32 layers)");
    println!("  3. Add LM head and sampling");
    println!("  4. Add tokenization");
}
