//! Benchmarking infrastructure for Rullur
//!
//! This crate provides comprehensive benchmarking tools to measure and compare
//! Rullur's performance against other inference engines like Modular MAX and vLLM.
//!
//! # Goals
//! - Establish baseline performance metrics
//! - Identify optimization opportunities
//! - Track performance regressions in CI
//! - Compare against competitive solutions

pub mod comparison;
pub mod metrics;
pub mod multi_model;
pub mod output_schema;
pub mod profiling;
pub mod real_workload;
pub mod reporting;
pub mod runner;
pub mod single_model;

use serde::{Deserialize, Serialize};

/// Configuration for a benchmark run
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkConfig {
    /// Number of warmup iterations (not measured)
    pub warmup_iterations: usize,

    /// Number of measured iterations
    pub iterations: usize,

    /// Input sequence length
    pub input_length: usize,

    /// Output sequence length (tokens to generate)
    pub output_length: usize,

    /// Batch size
    pub batch_size: usize,

    /// Backend to use (cpu, cuda, etc.)
    pub backend: String,
}

impl Default for BenchmarkConfig {
    fn default() -> Self {
        Self {
            warmup_iterations: 5,
            iterations: 100,
            input_length: 128,
            output_length: 32,
            batch_size: 1,
            backend: "cpu".to_string(),
        }
    }
}

/// Results from a single benchmark run
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkResult {
    /// Name of the benchmark
    pub name: String,

    /// Configuration used
    pub config: BenchmarkConfig,

    /// Time to first token (TTFT) in milliseconds
    pub time_to_first_token_ms: f64,

    /// Time per output token (TPOT) in milliseconds
    pub time_per_output_token_ms: f64,

    /// Total end-to-end latency in milliseconds
    pub total_latency_ms: f64,

    /// Throughput in tokens per second
    pub throughput_tokens_per_sec: f64,

    /// Memory usage in MB
    pub memory_usage_mb: f64,

    /// Standard deviation of latency measurements
    pub latency_std_dev_ms: f64,
}

/// Comparison between two benchmark results
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BenchmarkComparison {
    pub baseline_name: String,
    pub candidate_name: String,
    pub ttft_speedup: f64, // > 1.0 means candidate is faster
    pub tpot_speedup: f64,
    pub throughput_improvement: f64,
    pub memory_ratio: f64, // < 1.0 means candidate uses less memory
    /// Whether the baseline data is estimated (not measured).
    /// Estimated baselines are directional references only and NOT suitable
    /// for production performance claims.
    pub baseline_estimated: bool,
}

impl BenchmarkComparison {
    pub fn new(baseline: &BenchmarkResult, candidate: &BenchmarkResult) -> Self {
        Self {
            baseline_name: baseline.name.clone(),
            candidate_name: candidate.name.clone(),
            ttft_speedup: baseline.time_to_first_token_ms / candidate.time_to_first_token_ms,
            tpot_speedup: baseline.time_per_output_token_ms / candidate.time_per_output_token_ms,
            throughput_improvement: candidate.throughput_tokens_per_sec
                / baseline.throughput_tokens_per_sec,
            memory_ratio: candidate.memory_usage_mb / baseline.memory_usage_mb,
            baseline_estimated: false,
        }
    }

    /// Create a comparison with explicit baseline source tracking.
    pub fn with_baseline_source(
        baseline: &BenchmarkResult,
        candidate: &BenchmarkResult,
        estimated: bool,
    ) -> Self {
        Self {
            baseline_name: baseline.name.clone(),
            candidate_name: candidate.name.clone(),
            ttft_speedup: baseline.time_to_first_token_ms / candidate.time_to_first_token_ms,
            tpot_speedup: baseline.time_per_output_token_ms / candidate.time_per_output_token_ms,
            throughput_improvement: candidate.throughput_tokens_per_sec
                / baseline.throughput_tokens_per_sec,
            memory_ratio: candidate.memory_usage_mb / baseline.memory_usage_mb,
            baseline_estimated: estimated,
        }
    }

    /// Print a human-readable comparison summary
    pub fn print_summary(&self) {
        println!("\n=== Benchmark Comparison ===");
        println!("Baseline: {}", self.baseline_name);
        println!("Candidate: {}", self.candidate_name);
        println!();
        println!("Time to First Token: {:.2}x", self.ttft_speedup);
        println!("Time per Output Token: {:.2}x", self.tpot_speedup);
        println!("Throughput: {:.2}x", self.throughput_improvement);
        println!("Memory Usage: {:.2}x", self.memory_ratio);

        if self.tpot_speedup > 1.05 {
            println!(
                "\n✅ Candidate is {:.1}% faster!",
                (self.tpot_speedup - 1.0) * 100.0
            );
        } else if self.tpot_speedup < 0.95 {
            println!(
                "\n❌ Candidate is {:.1}% slower",
                (1.0 - self.tpot_speedup) * 100.0
            );
        } else {
            println!("\n➡️  Performance is similar (within 5%)");
        }
    }
}

/// Comprehensive benchmark suite
pub struct BenchmarkSuite {
    #[cfg(feature = "synthetic")]
    #[allow(deprecated)]
    pub single_model: single_model::SingleModelBench,
    #[cfg(feature = "synthetic")]
    pub multi_model: multi_model::MultiModelBench,
}

impl BenchmarkSuite {
    pub fn new() -> Self {
        Self {
            #[cfg(feature = "synthetic")]
            #[allow(deprecated)]
            single_model: single_model::SingleModelBench::new(),
            #[cfg(feature = "synthetic")]
            multi_model: multi_model::MultiModelBench::new(),
        }
    }

    /// Run all benchmarks and return results
    // `config` and `results` are only used by the feature-gated synthetic suites.
    #[cfg_attr(not(feature = "synthetic"), allow(unused_variables, unused_mut))]
    pub fn run_all(&self, config: BenchmarkConfig) -> Vec<BenchmarkResult> {
        let mut results = Vec::new();

        // Single-model benchmarks (only if synthetic feature is enabled)
        #[cfg(feature = "synthetic")]
        {
            println!("Running single-model benchmarks...");
            #[allow(deprecated)]
            results.extend(self.single_model.run_all(&config));
        }

        // Multi-model benchmarks (only if synthetic feature is enabled)
        #[cfg(feature = "synthetic")]
        {
            println!("Running multi-model benchmarks...");
            results.extend(self.multi_model.run_all(&config));
        }

        results
    }
}

impl Default for BenchmarkSuite {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_benchmark_comparison() {
        let baseline = BenchmarkResult {
            name: "baseline".to_string(),
            config: BenchmarkConfig::default(),
            time_to_first_token_ms: 100.0,
            time_per_output_token_ms: 10.0,
            total_latency_ms: 420.0,
            throughput_tokens_per_sec: 100.0,
            memory_usage_mb: 1000.0,
            latency_std_dev_ms: 5.0,
        };

        let candidate = BenchmarkResult {
            name: "candidate".to_string(),
            config: BenchmarkConfig::default(),
            time_to_first_token_ms: 80.0,
            time_per_output_token_ms: 8.0,
            total_latency_ms: 336.0,
            throughput_tokens_per_sec: 125.0,
            memory_usage_mb: 800.0,
            latency_std_dev_ms: 4.0,
        };

        let comparison = BenchmarkComparison::new(&baseline, &candidate);

        assert_eq!(comparison.ttft_speedup, 1.25); // 25% faster
        assert_eq!(comparison.tpot_speedup, 1.25);
        assert_eq!(comparison.throughput_improvement, 1.25);
        assert_eq!(comparison.memory_ratio, 0.8); // 20% less memory
    }
}
