//! Info command implementation

use anyhow::{Context, Result};
use colored::Colorize;
use rullur_format::MmapRullurReader;
use std::path::PathBuf;

pub fn run(file: PathBuf) -> Result<()> {
    let reader = MmapRullurReader::open(&file).context("Failed to open .rullur file")?;

    let metadata = reader.metadata();

    println!();
    println!("{}", "═══ .rullur File Information ═══".cyan().bold());
    println!();

    println!("{}", "Model Metadata".bold());
    println!(
        "  {} {}",
        "Architecture:".bold(),
        metadata.architecture.as_str()
    );
    println!("  {} {}", "Hidden size:".bold(), metadata.hidden_size);
    println!("  {} {}", "Layers:".bold(), metadata.num_layers);
    println!("  {} {}", "Attention heads:".bold(), metadata.num_heads);
    println!("  {} {}", "KV heads:".bold(), metadata.num_kv_heads);
    println!("  {} {}", "Vocabulary size:".bold(), metadata.vocab_size);
    println!(
        "  {} {}",
        "Max sequence length:".bold(),
        metadata.max_seq_len
    );
    println!();

    println!("{}", "File Information".bold());
    println!("  {} {}", "Format:".bold(), ".rullur v1.0");
    println!(
        "  {} {}",
        "Source format:".bold(),
        metadata.source_format.as_str()
    );
    println!("  {} {}", "Total tensors:".bold(), metadata.tensor_count);
    println!(
        "  {} {}",
        "Total size:".bold(),
        humansize::format_size(metadata.total_size as u64, humansize::BINARY)
    );

    if metadata.creation_time > 0 {
        let dt = chrono::DateTime::from_timestamp(metadata.creation_time as i64, 0);
        if let Some(dt) = dt {
            println!(
                "  {} {}",
                "Created:".bold(),
                dt.format("%Y-%m-%d %H:%M:%S UTC")
            );
        }
    }

    println!();

    // Sample some tensors
    println!("{}", "Sample Tensors (first 5)".bold());
    let tensor_names = reader.tensor_names();

    for (i, name) in tensor_names.iter().take(5).enumerate() {
        if let Ok(tensor) = reader.get_tensor(name) {
            println!("  {} {}", format!("{}.", i + 1).bold(), name);
            println!("    Shape: {:?}", tensor.shape());
            println!("    Type:  {:?}", tensor.dtype());
            println!(
                "    Size:  {}",
                humansize::format_size(tensor.size_bytes() as u64, humansize::BINARY)
            );
        }
    }

    if tensor_names.len() > 5 {
        println!(
            "  {} ({} more tensors not shown)",
            "...".dimmed(),
            tensor_names.len() - 5
        );
    }

    println!();

    Ok(())
}
