//! Validate command implementation

use anyhow::{Context, Result};
use colored::Colorize;
use indicatif::{ProgressBar, ProgressStyle};
use rullur_format::MmapRullurReader;
use std::path::PathBuf;

pub fn run(file: PathBuf) -> Result<()> {
    println!();
    println!("{} Validating: {}", "→".cyan(), file.display());
    println!();

    let pb = ProgressBar::new_spinner();
    pb.set_style(
        ProgressStyle::default_spinner()
            .template("{spinner:.green} {msg}")
            .unwrap(),
    );
    pb.enable_steady_tick(std::time::Duration::from_millis(100));

    // Open and validate
    pb.set_message("Opening file...");
    let reader = MmapRullurReader::open(&file).context("Failed to open .rullur file")?;

    pb.set_message("Validating header...");
    let metadata = reader.metadata();
    println!("{} Header validation passed", "✓".green());

    pb.set_message("Validating tensor index...");
    let tensor_count = reader.tensor_count();
    println!(
        "{} Tensor index validated ({} tensors)",
        "✓".green(),
        tensor_count
    );

    // Validate each tensor's checksum
    pb.set_message(format!("Validating {} tensors...", tensor_count));
    let mut errors = Vec::new();

    let tensor_names = reader.tensor_names();
    for (i, name) in tensor_names.iter().enumerate() {
        pb.set_message(format!("Validating {}/{}: {}", i + 1, tensor_count, name));

        match reader.get_tensor(name) {
            Ok(_tensor) => {
                // The reader already validates checksums on access
                // If we got here, the checksum is valid
            }
            Err(e) => {
                errors.push(format!("Failed to read tensor '{}': {}", name, e));
            }
        }
    }

    pb.finish_and_clear();

    if errors.is_empty() {
        println!("{} All tensor checksums validated", "✓".green());
        println!();
        println!("{}", "✓ File validation passed!".green().bold());
        println!();
        println!("  {} {}", "Format version:".bold(), "1.0");
        println!(
            "  {} {}",
            "Architecture:".bold(),
            metadata.architecture.as_str()
        );
        println!("  {} {}", "Total tensors:".bold(), tensor_count);
        println!(
            "  {} {}",
            "Total size:".bold(),
            humansize::format_size(metadata.total_size as u64, humansize::BINARY)
        );
        println!();
    } else {
        println!(
            "{} Validation failed with {} errors:",
            "✗".red(),
            errors.len()
        );
        for error in errors {
            println!("  {} {}", "•".red(), error);
        }
        println!();
        anyhow::bail!("Validation failed");
    }

    Ok(())
}
