//! Run command - Text generation inference

use anyhow::{bail, Context, Result};
use colored::*;
use indicatif::{ProgressBar, ProgressStyle};
use std::path::PathBuf;
use std::time::Instant;
use tokenizers::Tokenizer;

use crate::llama::{LlamaConfig, LlamaModel};
use rullur_model_loader::SafeTensorsLoader;

/// Run text generation on a model
pub fn run(
    model_path: PathBuf,
    prompt: String,
    max_tokens: usize,
    temperature: f32,
    top_p: f32,
    verbose: bool,
) -> Result<()> {
    println!("{} {:?}", "Loading model from:".cyan().bold(), model_path);

    // Validate model path
    if !model_path.exists() {
        bail!("Model path does not exist: {:?}", model_path);
    }

    // Load config
    let config_path = model_path.join("config.json");
    if !config_path.exists() {
        bail!("config.json not found in model directory");
    }

    let config_str = std::fs::read_to_string(&config_path).context("Failed to read config.json")?;
    let config_json: serde_json::Value =
        serde_json::from_str(&config_str).context("Failed to parse config.json")?;

    // Extract model parameters
    let hidden_size = config_json["hidden_size"].as_u64().unwrap_or(2048) as usize;
    let num_layers = config_json["num_hidden_layers"].as_u64().unwrap_or(24) as usize;
    let num_heads = config_json["num_attention_heads"].as_u64().unwrap_or(16) as usize;
    let num_kv_heads = config_json["num_key_value_heads"]
        .as_u64()
        .unwrap_or(num_heads as u64) as usize;
    let vocab_size = config_json["vocab_size"].as_u64().unwrap_or(32000) as usize;
    let intermediate_size = config_json["intermediate_size"]
        .as_u64()
        .unwrap_or(hidden_size as u64 * 4) as usize;
    let rms_norm_eps = config_json["rms_norm_eps"].as_f64().unwrap_or(1e-6) as f32;
    let rope_theta = config_json["rope_theta"].as_f64().unwrap_or(10000.0) as f32;
    let max_position_embeddings = config_json["max_position_embeddings"]
        .as_u64()
        .unwrap_or(8192) as usize;
    let tie_word_embeddings = config_json["tie_word_embeddings"].as_bool().unwrap_or(true);
    let eos_token_id = config_json["eos_token_id"].as_u64().unwrap_or(0) as u32;

    let model_type = config_json["model_type"].as_str().unwrap_or("unknown");

    println!("  {} {}", "Model type:".dimmed(), model_type);
    println!("  {} {}", "Hidden size:".dimmed(), hidden_size);
    println!("  {} {}", "Layers:".dimmed(), num_layers);
    println!(
        "  {} {} (KV: {})",
        "Attention heads:".dimmed(),
        num_heads,
        num_kv_heads
    );
    println!("  {} {}", "Vocab size:".dimmed(), vocab_size);
    if verbose {
        println!("  {} {}", "Intermediate size:".dimmed(), intermediate_size);
        println!("  {} {}", "RoPE theta:".dimmed(), rope_theta);
        println!(
            "  {} {}",
            "Max positions:".dimmed(),
            max_position_embeddings
        );
    }

    // Create LlamaConfig
    let config = LlamaConfig {
        hidden_size,
        intermediate_size,
        num_hidden_layers: num_layers,
        num_attention_heads: num_heads,
        num_kv_heads,
        vocab_size,
        rms_norm_eps,
        rope_theta,
        max_position_embeddings,
        tie_word_embeddings,
    };

    // Load tokenizer
    let tokenizer_path = model_path.join("tokenizer.json");
    let tokenizer = if tokenizer_path.exists() {
        println!("  {} Loading tokenizer...", "→".dimmed());
        Tokenizer::from_file(&tokenizer_path)
            .map_err(|e| anyhow::anyhow!("Failed to load tokenizer: {}", e))?
    } else {
        bail!("tokenizer.json not found. Please ensure the model has a tokenizer.");
    };

    // Find and load weights
    let weights_path = find_weights_file(&model_path)?;
    println!(
        "  {} Loading weights from {:?}...",
        "→".dimmed(),
        weights_path.file_name().unwrap()
    );

    let start = Instant::now();
    let loader = SafeTensorsLoader::from_file(&weights_path).context("Failed to load weights")?;

    // Build LLaMA model
    println!("  {} Building model...", "→".dimmed());
    let model =
        LlamaModel::from_safetensors(&loader, config).context("Failed to build LLaMA model")?;

    let load_time = start.elapsed();
    println!(
        "  {} Model loaded in {:.2}s",
        "✓".green(),
        load_time.as_secs_f32()
    );

    // Encode prompt
    println!();
    println!("{} \"{}\"", "Prompt:".cyan().bold(), prompt);

    let encoding = tokenizer
        .encode(prompt.clone(), true)
        .map_err(|e| anyhow::anyhow!("Failed to encode prompt: {}", e))?;

    let input_ids: Vec<u32> = encoding.get_ids().to_vec();
    let num_prompt_tokens = input_ids.len();

    if verbose {
        println!(
            "  {} Prompt tokens: {:?}",
            "→".dimmed(),
            &input_ids[..input_ids.len().min(20)]
        );
    }

    // Run generation
    println!();
    println!("{}", "Generating...".cyan().bold());

    let pb = ProgressBar::new((num_prompt_tokens + max_tokens) as u64);
    pb.set_style(
        ProgressStyle::default_bar()
            .template("{spinner:.green} [{elapsed_precise}] [{bar:40.cyan/blue}] {pos}/{len} tokens ({msg})")
            .unwrap()
            .progress_chars("█▓░"),
    );

    let start = Instant::now();

    // Initialize KV cache
    let mut kv_cache =
        crate::llama::KVCache::new(model.config.num_hidden_layers, model.config.num_kv_heads);

    // Process prompt tokens (prefill)
    pb.set_message("prefill");
    let mut last_logits = vec![0.0f32; vocab_size];
    for (pos, &token_id) in input_ids.iter().enumerate() {
        last_logits = model.forward(token_id, pos, &mut kv_cache);
        pb.set_position(pos as u64 + 1);
    }

    let prefill_time = start.elapsed();
    let prefill_speed = num_prompt_tokens as f32 / prefill_time.as_secs_f32();

    // Generate new tokens
    pb.set_message("decode");
    let mut generated_tokens = Vec::new();
    let mut pos = num_prompt_tokens;

    let decode_start = Instant::now();

    for pos in num_prompt_tokens..(num_prompt_tokens + max_tokens) {
        let i = pos - num_prompt_tokens;
        // Sample next token
        let next_token = sample_token(&last_logits, temperature, top_p);

        // Check for EOS
        if next_token == eos_token_id {
            if verbose {
                pb.println(format!("  {} EOS token reached", "→".dimmed()));
            }
            break;
        }

        generated_tokens.push(next_token);
        pb.set_position((num_prompt_tokens + i + 1) as u64);

        // Stream output (decode and print token)
        if let Ok(text) = tokenizer.decode(&[next_token], false) {
            pb.println(&text);
        }

        // Forward pass for next token
        last_logits = model.forward(next_token, pos, &mut kv_cache);
    }

    pb.finish_and_clear();

    let decode_time = decode_start.elapsed();
    let total_time = start.elapsed();
    let num_generated = generated_tokens.len();
    let decode_speed = if decode_time.as_secs_f32() > 0.0 {
        num_generated as f32 / decode_time.as_secs_f32()
    } else {
        0.0
    };

    // Decode full output
    let output_ids: Vec<u32> = input_ids
        .iter()
        .chain(generated_tokens.iter())
        .copied()
        .collect();

    let output_text = tokenizer
        .decode(&output_ids, true)
        .map_err(|e| anyhow::anyhow!("Failed to decode output: {}", e))?;

    println!();
    println!("{}", "═".repeat(60).dimmed());
    println!("{}", "Output:".green().bold());
    println!("{}", output_text);
    println!("{}", "═".repeat(60).dimmed());

    println!();
    println!("{}", "Statistics:".cyan().bold());
    println!("  {} {} tokens", "Prompt:".dimmed(), num_prompt_tokens);
    println!("  {} {} tokens", "Generated:".dimmed(), num_generated);
    println!();
    println!(
        "  {} {:.2}s ({:.1} tok/s)",
        "Prefill:".dimmed(),
        prefill_time.as_secs_f32(),
        prefill_speed
    );
    println!(
        "  {} {:.2}s ({:.1} tok/s)",
        "Decode:".dimmed(),
        decode_time.as_secs_f32(),
        decode_speed
    );
    println!("  {} {:.2}s", "Total:".dimmed(), total_time.as_secs_f32());

    Ok(())
}

/// Sample a token from logits using temperature and top-p
fn sample_token(logits: &[f32], temperature: f32, top_p: f32) -> u32 {
    if temperature <= 0.0 {
        // Greedy: return argmax
        return logits
            .iter()
            .enumerate()
            .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
            .map(|(idx, _)| idx as u32)
            .unwrap_or(0);
    }

    // Apply temperature
    let scaled: Vec<f32> = logits.iter().map(|&l| l / temperature).collect();

    // Softmax
    let max_logit = scaled.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let exp_logits: Vec<f32> = scaled.iter().map(|&l| (l - max_logit).exp()).collect();
    let sum_exp: f32 = exp_logits.iter().sum();
    let probs: Vec<f32> = exp_logits.iter().map(|&e| e / sum_exp).collect();

    // Top-p (nucleus) sampling
    let mut indexed: Vec<(usize, f32)> = probs.iter().cloned().enumerate().collect();
    indexed.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap());

    let mut cumsum = 0.0;
    let mut cutoff_idx = indexed.len();
    for (i, (_, p)) in indexed.iter().enumerate() {
        cumsum += p;
        if cumsum > top_p {
            cutoff_idx = i + 1;
            break;
        }
    }

    // Renormalize
    let candidates = &indexed[..cutoff_idx];
    let total: f32 = candidates.iter().map(|(_, p)| p).sum();
    let normalized: Vec<(usize, f32)> = candidates
        .iter()
        .map(|(idx, p)| (*idx, p / total))
        .collect();

    // Sample
    let r: f32 = rand::random();
    let mut cumsum = 0.0;
    for (idx, p) in normalized {
        cumsum += p;
        if r < cumsum {
            return idx as u32;
        }
    }

    // Fallback to greedy
    logits
        .iter()
        .enumerate()
        .max_by(|(_, a), (_, b)| a.partial_cmp(b).unwrap())
        .map(|(idx, _)| idx as u32)
        .unwrap_or(0)
}

/// Find the weights file in the model directory
fn find_weights_file(model_path: &PathBuf) -> Result<PathBuf> {
    // Check for different weight file formats
    let candidates = [
        "model.safetensors",
        "pytorch_model.bin",
        "model-00001-of-00001.safetensors",
        "model-00001-of-00002.safetensors",
    ];

    for candidate in candidates {
        let path = model_path.join(candidate);
        if path.exists() {
            return Ok(path);
        }
    }

    // Look for any .safetensors file
    if let Ok(entries) = std::fs::read_dir(model_path) {
        for entry in entries.flatten() {
            let path = entry.path();
            if path
                .extension()
                .map(|e| e == "safetensors")
                .unwrap_or(false)
            {
                return Ok(path);
            }
        }
    }

    bail!(
        "No weight files found in {:?}. Expected model.safetensors or similar.",
        model_path
    )
}

/// List available models in cache
#[allow(dead_code)]
pub fn list_models() -> Result<Vec<PathBuf>> {
    let cache_dir = super::download::get_cache_dir();
    let mut models = Vec::new();

    if cache_dir.exists() {
        for entry in std::fs::read_dir(&cache_dir)? {
            let entry = entry?;
            let path = entry.path();
            if path.is_dir() && path.join("config.json").exists() {
                models.push(path);
            }
        }
    }

    Ok(models)
}
