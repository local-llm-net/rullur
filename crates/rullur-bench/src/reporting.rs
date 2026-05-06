//! Reporting utilities for benchmark results
//!
//! Provides various output formats:
//! - Human-readable console output
//! - JSON for machine processing
//! - Markdown for documentation
//! - CSV for data analysis

use crate::{BenchmarkComparison, BenchmarkResult};
use serde_json;
use std::fs::File;
use std::io::Write;
use std::path::Path;

/// Report format options
#[derive(Debug, Clone)]
pub enum ReportFormat {
    Console,
    JSON,
    Markdown,
    CSV,
}

/// Generate a report in the specified format
pub fn generate_report(
    results: &[BenchmarkResult],
    format: ReportFormat,
) -> Result<String, std::io::Error> {
    match format {
        ReportFormat::Console => Ok(format_console(results)),
        ReportFormat::JSON => format_json(results),
        ReportFormat::Markdown => Ok(format_markdown(results)),
        ReportFormat::CSV => Ok(format_csv(results)),
    }
}

/// Save a report to a file
pub fn save_report(
    results: &[BenchmarkResult],
    format: ReportFormat,
    path: &Path,
) -> Result<(), std::io::Error> {
    let report = generate_report(results, format)?;
    let mut file = File::create(path)?;
    file.write_all(report.as_bytes())?;
    Ok(())
}

/// Format results for console output
fn format_console(results: &[BenchmarkResult]) -> String {
    let mut output = String::new();

    output.push_str("\n╔════════════════════════════════════════════════════════════════╗\n");
    output.push_str("║               RULLUR BENCHMARK RESULTS                         ║\n");
    output.push_str("╚════════════════════════════════════════════════════════════════╝\n\n");

    for result in results {
        output.push_str(&format!("Benchmark: {}\n", result.name));
        output.push_str(&format!(
            "  Config: input={}, output={}, batch={}, backend={}\n",
            result.config.input_length,
            result.config.output_length,
            result.config.batch_size,
            result.config.backend
        ));
        output.push_str("\n");
        output.push_str(&format!(
            "  Time to First Token: {:.2} ms\n",
            result.time_to_first_token_ms
        ));
        output.push_str(&format!(
            "  Time per Output Token: {:.2} ms\n",
            result.time_per_output_token_ms
        ));
        output.push_str(&format!(
            "  Total Latency: {:.2} ms\n",
            result.total_latency_ms
        ));
        output.push_str(&format!(
            "  Throughput: {:.2} tokens/sec\n",
            result.throughput_tokens_per_sec
        ));
        output.push_str(&format!(
            "  Memory Usage: {:.2} MB\n",
            result.memory_usage_mb
        ));
        output.push_str(&format!(
            "  Latency Std Dev: {:.2} ms\n",
            result.latency_std_dev_ms
        ));
        output.push_str("\n");
        output.push_str("────────────────────────────────────────────────────────────────\n\n");
    }

    output
}

/// Format results as JSON
fn format_json(results: &[BenchmarkResult]) -> Result<String, std::io::Error> {
    serde_json::to_string_pretty(results)
        .map_err(|e| std::io::Error::new(std::io::ErrorKind::Other, e))
}

/// Format results as Markdown table
fn format_markdown(results: &[BenchmarkResult]) -> String {
    let mut output = String::new();

    output.push_str("# Rullur Benchmark Results\n\n");
    output.push_str(
        "| Benchmark | TTFT (ms) | TPOT (ms) | Latency (ms) | Throughput (tok/s) | Memory (MB) |\n",
    );
    output.push_str(
        "|-----------|-----------|-----------|--------------|-------------------|-------------|\n",
    );

    for result in results {
        output.push_str(&format!(
            "| {} | {:.2} | {:.2} | {:.2} | {:.2} | {:.2} |\n",
            result.name,
            result.time_to_first_token_ms,
            result.time_per_output_token_ms,
            result.total_latency_ms,
            result.throughput_tokens_per_sec,
            result.memory_usage_mb
        ));
    }

    output.push_str("\n## Configuration\n\n");
    if let Some(first) = results.first() {
        output.push_str(&format!("- Input Length: {}\n", first.config.input_length));
        output.push_str(&format!(
            "- Output Length: {}\n",
            first.config.output_length
        ));
        output.push_str(&format!("- Batch Size: {}\n", first.config.batch_size));
        output.push_str(&format!("- Backend: {}\n", first.config.backend));
        output.push_str(&format!("- Iterations: {}\n", first.config.iterations));
    }

    output
}

/// Format results as CSV
fn format_csv(results: &[BenchmarkResult]) -> String {
    let mut output = String::new();

    // Header
    output.push_str("benchmark,ttft_ms,tpot_ms,latency_ms,throughput_tok_s,memory_mb,");
    output.push_str("input_len,output_len,batch_size,backend\n");

    // Data rows
    for result in results {
        output.push_str(&format!(
            "{},{:.2},{:.2},{:.2},{:.2},{:.2},{},{},{},{}\n",
            result.name,
            result.time_to_first_token_ms,
            result.time_per_output_token_ms,
            result.total_latency_ms,
            result.throughput_tokens_per_sec,
            result.memory_usage_mb,
            result.config.input_length,
            result.config.output_length,
            result.config.batch_size,
            result.config.backend
        ));
    }

    output
}

/// Print a summary table of results
pub fn print_summary_table(results: &[BenchmarkResult]) {
    println!("\n{}", format_console(results));
}

/// Print a comparison table
pub fn print_comparison_table(comparisons: &[BenchmarkComparison]) {
    if comparisons.is_empty() {
        return;
    }

    println!("\n╔════════════════════════════════════════════════════════════════╗");
    println!("║             PERFORMANCE COMPARISON SUMMARY                     ║");
    println!("╚════════════════════════════════════════════════════════════════╝\n");

    println!(
        "{:<30} {:>12} {:>12} {:>12} {:>12}",
        "Comparison", "TTFT", "TPOT", "Throughput", "Memory"
    );
    println!("{}", "─".repeat(80));

    for comp in comparisons {
        let name = format!(
            "{} vs {}",
            truncate(&comp.candidate_name, 15),
            truncate(&comp.baseline_name, 12)
        );

        println!(
            "{:<30} {:>11.2}x {:>11.2}x {:>11.2}x {:>11.2}x",
            name,
            comp.ttft_speedup,
            comp.tpot_speedup,
            comp.throughput_improvement,
            comp.memory_ratio
        );
    }

    println!();
}

/// Export results to multiple formats
pub fn export_all_formats(
    results: &[BenchmarkResult],
    output_dir: &Path,
) -> Result<(), std::io::Error> {
    std::fs::create_dir_all(output_dir)?;

    // JSON
    save_report(
        results,
        ReportFormat::JSON,
        &output_dir.join("results.json"),
    )?;

    // Markdown
    save_report(
        results,
        ReportFormat::Markdown,
        &output_dir.join("results.md"),
    )?;

    // CSV
    save_report(results, ReportFormat::CSV, &output_dir.join("results.csv"))?;

    println!("✅ Exported results to {}", output_dir.display());
    println!("   - results.json");
    println!("   - results.md");
    println!("   - results.csv");

    Ok(())
}

fn truncate(s: &str, max_len: usize) -> String {
    if s.len() <= max_len {
        s.to_string()
    } else {
        format!("{}...", &s[..max_len - 3])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::BenchmarkConfig;

    fn create_test_result() -> BenchmarkResult {
        BenchmarkResult {
            name: "test_benchmark".to_string(),
            config: BenchmarkConfig::default(),
            time_to_first_token_ms: 10.0,
            time_per_output_token_ms: 5.0,
            total_latency_ms: 170.0,
            throughput_tokens_per_sec: 200.0,
            memory_usage_mb: 100.0,
            latency_std_dev_ms: 1.0,
        }
    }

    #[test]
    fn test_format_console() {
        let results = vec![create_test_result()];
        let output = format_console(&results);
        assert!(output.contains("test_benchmark"));
        assert!(output.contains("10.00 ms"));
    }

    #[test]
    fn test_format_json() {
        let results = vec![create_test_result()];
        let output = format_json(&results).unwrap();
        assert!(output.contains("test_benchmark"));
        assert!(output.contains("time_to_first_token_ms"));
    }

    #[test]
    fn test_format_markdown() {
        let results = vec![create_test_result()];
        let output = format_markdown(&results);
        assert!(output.contains("# Rullur Benchmark Results"));
        assert!(output.contains("test_benchmark"));
    }

    #[test]
    fn test_format_csv() {
        let results = vec![create_test_result()];
        let output = format_csv(&results);
        assert!(output.contains("benchmark,ttft_ms"));
        assert!(output.contains("test_benchmark"));
    }
}
