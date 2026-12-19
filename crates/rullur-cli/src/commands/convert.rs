//! Convert command implementation

use anyhow::{bail, Context, Result};
use colored::Colorize;
use indicatif::{ProgressBar, ProgressStyle};
use rullur_format::converters::{
    convert_gguf_to_rullur, convert_safetensors_to_rullur, ConvertOptions, QuantizeOption,
};
use std::path::{Path, PathBuf};

pub fn run(input: PathBuf, output: PathBuf, quantize: Option<String>, verbose: bool) -> Result<()> {
    // Validate input file exists
    if !input.exists() {
        bail!(
            "Input file does not exist: {}\n  \n  {}",
            input.display(),
            "Check the file path and try again.".yellow()
        );
    }

    // Check input file size
    let input_size = std::fs::metadata(&input)
        .context("Failed to read input file metadata")?
        .len();

    if input_size == 0 {
        bail!("Input file is empty: {}", input.display());
    }

    if input_size > 100 * 1024 * 1024 * 1024 {
        // 100 GB
        println!(
            "{} Large file detected ({})  conversion may take a while...",
            "⚠".yellow(),
            humansize::format_size(input_size, humansize::BINARY)
        );
    }

    // Validate output path parent directory exists
    if let Some(parent) = output.parent() {
        if !parent.as_os_str().is_empty() && !parent.exists() {
            bail!(
                "Output directory does not exist: {}\n  \n  {}",
                parent.display(),
                format!("Create it with: mkdir -p {}", parent.display()).yellow()
            );
        }
    }

    // Detect input format
    let format = detect_format(&input)?;
    println!("{} Detected format: {}", "→".cyan(), format.bold());

    if let Some(q) = quantize {
        parse_quantize_option(&q)?;
        bail!("Quantization during conversion is not yet supported. Omit --quantize to convert without quantization.");
    }

    // Check if output file already exists
    if output.exists() {
        println!(
            "{} Output file already exists and will be overwritten: {}",
            "⚠".yellow(),
            output.display()
        );
    }

    // Show configuration
    println!("{} Input:  {}", "→".cyan(), input.display());
    println!("{} Output: {}", "→".cyan(), output.display());
    println!();

    // Create progress bar if not verbose
    let pb = if !verbose {
        let pb = ProgressBar::new_spinner();
        pb.set_style(
            ProgressStyle::default_spinner()
                .template("{spinner:.green} {msg}")
                .unwrap(),
        );
        pb.set_message("Converting...");
        pb.enable_steady_tick(std::time::Duration::from_millis(100));
        Some(pb)
    } else {
        None
    };

    // Convert based on format
    let stats = match format.as_str() {
        "safetensors" => {
            let options = ConvertOptions {
                verbose,
                quantize: None,
            };
            convert_safetensors_to_rullur(&input, &output, options)
                .context(format!("Failed to convert SafeTensors file\n  \n  {}\n  {}",
                    "The file may be corrupted or not a valid SafeTensors file.".yellow(),
                    "Verify the file with: python -c \"from safetensors import safe_open; safe_open('model.safetensors', framework='pt')\"".dimmed()))?
        }
        "gguf" => convert_gguf_to_rullur(&input, &output, verbose).context(format!(
            "Failed to convert GGUF file\n  \n  {}\n  {}",
            "The file may be corrupted or not a valid GGUF file.".yellow(),
            "GGUF files should start with 'GGUF' magic bytes.".dimmed()
        ))?,
        _ => bail!(
            "Unsupported format: {}\n  \n  {}",
            format,
            "Supported formats: .safetensors, .gguf".yellow()
        ),
    };

    if let Some(pb) = pb {
        pb.finish_and_clear();
    }

    // Show results
    println!("{}", "✓ Conversion complete!".green().bold());
    println!();
    println!(
        "  {} {} tensors",
        "Converted:".bold(),
        stats.tensors_converted
    );
    println!(
        "  {} {}",
        "Original size:".bold(),
        humansize::format_size(stats.original_size, humansize::BINARY)
    );
    println!(
        "  {} {}",
        "Output size:".bold(),
        humansize::format_size(stats.output_size, humansize::BINARY)
    );

    if stats.output_size < stats.original_size {
        let reduction = stats.size_reduction();
        println!("  {} {:.1}%", "Size reduction:".bold(), reduction);
        println!(
            "  {} {:.2}x",
            "Compression:".bold(),
            stats.compression_ratio()
        );
    }

    println!(
        "  {} {} ({:.2}%)",
        "Padding overhead:".bold(),
        humansize::format_size(stats.padding_bytes, humansize::BINARY),
        stats.padding_percentage
    );
    println!("  {} {:.2}s", "Time taken:".bold(), stats.conversion_time);
    println!();

    Ok(())
}

fn detect_format(path: &Path) -> Result<String> {
    let ext = path.extension().and_then(|s| s.to_str()).context(format!(
        "Failed to get file extension from: {}\n  \n  {}",
        path.display(),
        "File must have a valid extension (.safetensors, .gguf)".yellow()
    ))?;

    match ext {
        "safetensors" => Ok("safetensors".to_string()),
        "gguf" => Ok("gguf".to_string()),
        "bin" | "pt" | "pth" => {
            bail!("PyTorch .{} files are not yet supported\n  \n  {}\n  {}",
                ext,
                "Convert to SafeTensors first:".yellow(),
                "python -c \"from transformers import AutoModel; m = AutoModel.from_pretrained('...'); m.save_pretrained('...', safe_serialization=True)\"".dimmed())
        }
        _ => bail!(
            "Unknown file extension: .{}\n  \n  {}\n  {}",
            ext,
            "Supported formats:".yellow(),
            ".safetensors, .gguf".dimmed()
        ),
    }
}

pub const QUANTIZE_VALUES: &str =
    "int8, int4, nf4, tq4, tq4-64, tq4-128, tq4-256, tq3, tq3-64, tq3-128, tq3-256";

fn parse_quantize_option(s: &str) -> Result<QuantizeOption> {
    match s.to_lowercase().as_str() {
        "int8" => Ok(QuantizeOption::INT8),
        "int4" => Ok(QuantizeOption::INT4 { group_size: 128 }),
        "nf4" => Ok(QuantizeOption::NF4),
        "tq4" => Ok(QuantizeOption::TQ4 { dim: 128 }),
        "tq4-64" => Ok(QuantizeOption::TQ4 { dim: 64 }),
        "tq4-128" => Ok(QuantizeOption::TQ4 { dim: 128 }),
        "tq4-256" => Ok(QuantizeOption::TQ4 { dim: 256 }),
        "tq3" => Ok(QuantizeOption::TQ3 { dim: 128 }),
        "tq3-64" => Ok(QuantizeOption::TQ3 { dim: 64 }),
        "tq3-128" => Ok(QuantizeOption::TQ3 { dim: 128 }),
        "tq3-256" => Ok(QuantizeOption::TQ3 { dim: 256 }),
        _ => bail!("Unknown quantization option: {s}. Valid options: {QUANTIZE_VALUES}"),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use QuantizeOption::*;

    #[test]
    fn parses_quantize_options_case_insensitively() {
        assert!(matches!(parse_quantize_option("Int8"), Ok(INT8)));
        assert!(matches!(
            parse_quantize_option("int4"),
            Ok(INT4 { group_size: 128 })
        ));
        assert!(matches!(parse_quantize_option("NF4"), Ok(NF4)));
        for (suffix, expected) in [("", 128), ("-64", 64), ("-128", 128), ("-256", 256)] {
            assert!(
                matches!(parse_quantize_option(&format!("tq4{suffix}")), Ok(TQ4 { dim }) if dim == expected)
            );
            assert!(
                matches!(parse_quantize_option(&format!("Tq3{suffix}")), Ok(TQ3 { dim }) if dim == expected)
            );
        }
    }

    #[test]
    fn rejects_unknown_quantize_option() {
        let err = parse_quantize_option("tq4-32").unwrap_err();
        assert!(err
            .to_string()
            .contains("Unknown quantization option: tq4-32"));
    }

    #[test]
    fn quantization_fails_before_conversion_for_both_formats() {
        let dir = tempfile::tempdir().unwrap();
        let output = dir.path().join("out.rullur");
        std::fs::write(&output, b"keep").unwrap();
        for ext in ["safetensors", "gguf"] {
            let input = dir.path().join(format!("in.{ext}"));
            std::fs::write(&input, b"x").unwrap();
            let err = run(input, output.clone(), Some("int8".into()), true).unwrap_err();
            assert!(err.to_string().contains("not yet supported"), "{err}");
            assert_eq!(std::fs::read(&output).unwrap(), b"keep");
        }
    }
}
