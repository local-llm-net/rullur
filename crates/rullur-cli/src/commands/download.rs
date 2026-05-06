//! Download command - Fetches models from HuggingFace Hub

use anyhow::{Context, Result};
use colored::*;
use hf_hub::api::sync::Api;
use indicatif::{ProgressBar, ProgressStyle};
use std::fs::File;
use std::path::{Path, PathBuf};

/// Known small models that work well for testing
pub const RECOMMENDED_MODELS: &[(&str, &str)] = &[
    (
        "HuggingFaceTB/SmolLM2-135M",
        "SmolLM2 135M - Very small, fast for testing",
    ),
    (
        "HuggingFaceTB/SmolLM2-360M",
        "SmolLM2 360M - Small but capable",
    ),
    (
        "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        "TinyLlama 1.1B - Good balance of size/quality",
    ),
    ("microsoft/phi-2", "Phi-2 2.7B - High quality small model"),
    ("Qwen/Qwen2.5-0.5B", "Qwen2.5 0.5B - Very efficient"),
    ("google/gemma-2b", "Gemma 2B - Google's small model"),
];

/// Files needed for model inference
const MODEL_FILES: &[&str] = &["config.json", "tokenizer.json", "tokenizer_config.json"];

/// Weight file patterns (in priority order)
const WEIGHT_PATTERNS: &[&str] = &[
    "model.safetensors",
    "pytorch_model.bin",
    "model-00001-of-*.safetensors",
];

pub fn run(model_id: String, output_dir: Option<PathBuf>, list_recommended: bool) -> Result<()> {
    // Just list recommended models
    if list_recommended {
        println!("{}", "Recommended small models for testing:".cyan().bold());
        println!();
        for (model_id, description) in RECOMMENDED_MODELS {
            println!("  {} - {}", model_id.green(), description.dimmed());
        }
        println!();
        println!("Usage: {} download <MODEL_ID>", "rullur".cyan());
        println!(
            "Example: {} download HuggingFaceTB/SmolLM2-135M",
            "rullur".cyan()
        );
        return Ok(());
    }

    println!(
        "{} {}",
        "Downloading model:".cyan().bold(),
        model_id.green()
    );

    // Determine output directory
    let output_dir = output_dir.unwrap_or_else(|| {
        let cache_dir = dirs::cache_dir()
            .unwrap_or_else(|| PathBuf::from("."))
            .join("rullur")
            .join("models");

        // Create model-specific subdirectory
        let model_name = model_id.replace('/', "_");
        cache_dir.join(&model_name)
    });

    // Create output directory
    std::fs::create_dir_all(&output_dir)
        .with_context(|| format!("Failed to create output directory: {:?}", output_dir))?;

    println!("  {} {:?}", "Output directory:".dimmed(), output_dir);

    // Initialize HuggingFace API
    let api = Api::new().context("Failed to initialize HuggingFace API")?;
    let repo = api.model(model_id.clone());

    // Create progress bar
    let pb = ProgressBar::new_spinner();
    pb.set_style(
        ProgressStyle::default_spinner()
            .template("{spinner:.green} {msg}")
            .unwrap(),
    );

    // Download config files
    println!("  {} Downloading config files...", "→".dimmed());
    let mut downloaded_files = Vec::new();
    let mut missing_required = Vec::new();

    for filename in MODEL_FILES {
        pb.set_message(format!("Fetching {}...", filename));

        // Try hf-hub first, fall back to direct HTTP
        let result = repo.get(filename).ok().or_else(|| {
            // Fallback: download directly via HTTP
            download_file_direct(&model_id, filename, &output_dir).ok()
        });

        match result {
            Some(path) => {
                let dest = output_dir.join(filename);
                // Copy from cache to our directory if needed
                if path != dest && path.exists() {
                    std::fs::copy(&path, &dest)
                        .with_context(|| format!("Failed to copy {} from {:?}", filename, path))?;
                }
                downloaded_files.push(filename.to_string());
                println!("    {} {}", "✓".green(), filename);
            }
            None => {
                // tokenizer_config.json is optional
                if *filename == "tokenizer_config.json" {
                    println!("    {} {} (optional)", "○".dimmed(), filename);
                } else {
                    println!("    {} {} - download failed", "✗".red(), filename);
                    missing_required.push(*filename);
                }
            }
        }
    }

    // Warn if critical files are missing
    if !missing_required.is_empty() {
        println!();
        println!(
            "  {} Missing required files: {:?}",
            "Warning:".yellow(),
            missing_required
        );
        println!("    The model may not work without these files.");
    }

    // Download weight files
    println!("  {} Downloading model weights...", "→".dimmed());
    let mut weights_downloaded = false;

    for pattern in WEIGHT_PATTERNS {
        if weights_downloaded {
            break;
        }

        if pattern.contains('*') {
            // Handle sharded models (multiple files)
            // Try to download up to 100 shards
            let base_pattern = pattern.replace("-00001-of-*", "");
            for shard in 1..=100 {
                let shard_name = format!(
                    "{}-{:05}-of-{:05}.safetensors",
                    base_pattern.trim_end_matches(".safetensors"),
                    shard,
                    100 // We don't know total, try anyway
                );

                match repo.get(&shard_name) {
                    Ok(path) => {
                        let dest = output_dir.join(&shard_name);
                        if path != dest {
                            std::fs::copy(&path, &dest)?;
                        }
                        downloaded_files.push(shard_name.clone());
                        pb.set_message(format!("Downloaded {}", shard_name));
                        weights_downloaded = true;
                    }
                    Err(_) => {
                        if shard == 1 {
                            // First shard doesn't exist, try next pattern
                            break;
                        }
                        // No more shards
                        break;
                    }
                }
            }
        } else {
            // Single weight file
            pb.set_message(format!("Fetching {}...", pattern));
            match repo.get(pattern) {
                Ok(path) => {
                    let dest = output_dir.join(pattern);
                    if path != dest {
                        std::fs::copy(&path, &dest)
                            .with_context(|| format!("Failed to copy {}", pattern))?;
                    }
                    downloaded_files.push(pattern.to_string());
                    weights_downloaded = true;
                    println!("    {} {}", "✓".green(), pattern);
                }
                Err(_) => continue,
            }
        }
    }

    pb.finish_and_clear();

    if !weights_downloaded {
        println!(
            "{} No weight files found. Model may use a different format.",
            "Warning:".yellow()
        );
        println!(
            "  Try downloading manually from: https://huggingface.co/{}",
            model_id
        );
    }

    // Print summary
    println!();
    println!("{}", "Download complete!".green().bold());
    println!("  {} {}", "Model:".dimmed(), model_id);
    println!("  {} {:?}", "Location:".dimmed(), output_dir);
    println!("  {} {}", "Files:".dimmed(), downloaded_files.len());

    for file in &downloaded_files {
        let path = output_dir.join(file);
        if let Ok(meta) = std::fs::metadata(&path) {
            let size = humansize::format_size(meta.len(), humansize::BINARY);
            println!("    {} ({})", file.green(), size.dimmed());
        }
    }

    println!();
    println!("To run inference:");
    println!("  {} run --model {:?}", "rullur".cyan(), output_dir);

    Ok(())
}

/// Get the default cache directory for models
#[allow(dead_code)]
pub fn get_cache_dir() -> PathBuf {
    dirs::cache_dir()
        .unwrap_or_else(|| PathBuf::from("."))
        .join("rullur")
        .join("models")
}

/// Download a file directly from HuggingFace via HTTP
/// Returns the path to the downloaded file
fn download_file_direct(model_id: &str, filename: &str, output_dir: &Path) -> Result<PathBuf> {
    let url = format!(
        "https://huggingface.co/{}/resolve/main/{}",
        model_id, filename
    );

    let response = ureq::get(&url)
        .call()
        .with_context(|| format!("Failed to fetch {}", url))?;

    let dest = output_dir.join(filename);
    let mut file =
        File::create(&dest).with_context(|| format!("Failed to create file: {:?}", dest))?;

    let mut reader = response.into_reader();
    std::io::copy(&mut reader, &mut file)
        .with_context(|| format!("Failed to write {}", filename))?;

    Ok(dest)
}
