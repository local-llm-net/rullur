//! Benchmark command implementation

use anyhow::{Context, Result};
use colored::Colorize;
use indicatif::{ProgressBar, ProgressStyle};
use rullur_format::MmapRullurReader;
use std::path::PathBuf;

pub fn run(file: PathBuf, iterations: usize) -> Result<()> {
    println!();
    println!("{} Benchmarking: {}", "→".cyan(), file.display());
    println!("{} Iterations: {}", "→".cyan(), iterations);
    println!();

    // Get file size
    let file_size = std::fs::metadata(&file)
        .context("Failed to get file metadata")?
        .len();

    let pb = ProgressBar::new(iterations as u64);
    pb.set_style(
        ProgressStyle::default_bar()
            .template("{spinner:.green} [{bar:40.cyan/blue}] {pos}/{len} {msg}")
            .unwrap()
            .progress_chars("#>-"),
    );

    // Warm-up
    pb.set_message("Warming up...");
    for _ in 0..5 {
        let _reader = MmapRullurReader::open(&file)?;
    }

    // Benchmark loading
    pb.set_message("Benchmarking file open...");
    let mut load_times = Vec::with_capacity(iterations);

    for i in 0..iterations {
        pb.set_position(i as u64);
        let start = std::time::Instant::now();
        let _reader = MmapRullurReader::open(&file)?;
        let elapsed = start.elapsed();
        load_times.push(elapsed);
    }

    pb.finish_and_clear();

    // Calculate statistics
    let total: std::time::Duration = load_times.iter().sum();
    let avg = total / iterations as u32;
    let min = load_times.iter().min().unwrap();
    let max = load_times.iter().max().unwrap();

    // Calculate median
    let mut sorted = load_times.clone();
    sorted.sort();
    let median = sorted[iterations / 2];

    println!("{}", "Load Performance".bold());
    println!(
        "  {} {:.3}ms",
        "Average:".bold(),
        avg.as_secs_f64() * 1000.0
    );
    println!(
        "  {} {:.3}ms",
        "Median:".bold(),
        median.as_secs_f64() * 1000.0
    );
    println!("  {} {:.3}ms", "Min:".bold(), min.as_secs_f64() * 1000.0);
    println!("  {} {:.3}ms", "Max:".bold(), max.as_secs_f64() * 1000.0);
    println!();

    // Benchmark tensor access
    println!("{}", "Tensor Access Performance".bold());
    let reader = MmapRullurReader::open(&file)?;
    let tensor_count = reader.tensor_count();

    if tensor_count > 0 {
        let test_iterations = 1000;
        let mut access_times = Vec::with_capacity(test_iterations);

        for _ in 0..test_iterations {
            let start = std::time::Instant::now();
            let _ = reader.get_tensor_by_hash(0);
            let elapsed = start.elapsed();
            access_times.push(elapsed);
        }

        let total: std::time::Duration = access_times.iter().sum();
        let avg = total / test_iterations as u32;

        println!(
            "  {} {:.3}µs",
            "Average access time:".bold(),
            avg.as_secs_f64() * 1_000_000.0
        );
    }

    println!();

    // Throughput calculation
    let throughput = (file_size as f64) / avg.as_secs_f64() / (1024.0 * 1024.0 * 1024.0);
    println!("{}", "Metrics".bold());
    println!(
        "  {} {}",
        "File size:".bold(),
        humansize::format_size(file_size, humansize::BINARY)
    );
    println!("  {} {:.2} GB/s", "Throughput:".bold(), throughput);
    println!();

    Ok(())
}
