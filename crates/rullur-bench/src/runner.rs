//! Comprehensive benchmark runner
//!
//! Orchestrates all benchmarks and generates reports

use crate::comparison::{print_comparison_report, BaselineRegistry};
use crate::profiling::BottleneckAnalyzer;
use crate::real_workload::RealWorkloadBench;
use crate::reporting::{export_all_formats, print_summary_table, ReportFormat};
#[cfg(feature = "synthetic")]
use crate::BenchmarkSuite;
use crate::{BenchmarkConfig, BenchmarkResult};
use rullur_core::RullurError;
use std::path::Path;

/// Configuration for the benchmark runner
#[derive(Debug, Clone)]
pub struct RunnerConfig {
    /// Benchmark configuration
    pub benchmark_config: BenchmarkConfig,

    /// Enable profiling
    pub enable_profiling: bool,

    /// Enable real workload benchmarks
    pub enable_real_workloads: bool,

    /// Enable comparison with baselines
    pub enable_comparisons: bool,

    /// Output directory for reports
    pub output_dir: Option<String>,

    /// Generate all report formats
    pub export_all: bool,

    /// Enable the deprecated synthetic `sleep`-based bench suite.
    ///
    /// Defaults to `false`: the synthetic suite produces fabricated timing
    /// (`thread::sleep` simulations) and mock memory values, and must never
    /// be mixed into production benchmark claims. Use only for smoke-testing
    /// the report pipeline itself.
    pub enable_synthetic_simulated: bool,
}

impl Default for RunnerConfig {
    fn default() -> Self {
        Self {
            benchmark_config: BenchmarkConfig::default(),
            enable_profiling: true,
            enable_real_workloads: true,
            enable_comparisons: true,
            output_dir: None,
            export_all: false,
            enable_synthetic_simulated: false,
        }
    }
}

/// Comprehensive benchmark runner
pub struct BenchmarkRunner {
    config: RunnerConfig,
    #[cfg(feature = "synthetic")]
    suite: BenchmarkSuite,
    real_workload: Option<RealWorkloadBench>,
    baseline_registry: BaselineRegistry,
    bottleneck_analyzer: BottleneckAnalyzer,
}

impl BenchmarkRunner {
    pub fn new(config: RunnerConfig) -> Result<Self, RullurError> {
        let real_workload = if config.enable_real_workloads {
            Some(RealWorkloadBench::new()?)
        } else {
            None
        };

        Ok(Self {
            config,
            #[cfg(feature = "synthetic")]
            suite: BenchmarkSuite::new(),
            real_workload,
            baseline_registry: BaselineRegistry::new(),
            bottleneck_analyzer: BottleneckAnalyzer::new(),
        })
    }

    /// Run all benchmarks
    pub fn run_all(&mut self) -> Result<BenchmarkReport, RullurError> {
        println!("\n╔════════════════════════════════════════════════════════════════╗");
        println!("║           RULLUR COMPREHENSIVE BENCHMARK SUITE                 ║");
        println!("╚════════════════════════════════════════════════════════════════╝\n");

        let mut all_results = Vec::new();

        if self.config.enable_synthetic_simulated {
            #[cfg(feature = "synthetic")]
            {
                eprintln!(
                    "WARNING: synthetic `sleep`-based bench suite enabled — results are FABRICATED \
                     and must not be used as production evidence. Use RealBenchmarkRunner (serving \
                     feature) for measured numbers."
                );
                let simulated_results = self.suite.run_all(self.config.benchmark_config.clone());
                all_results.extend(simulated_results);
            }
            #[cfg(not(feature = "synthetic"))]
            {
                eprintln!(
                    "WARNING: enable_synthetic_simulated is set but the `synthetic` feature is not \
                     enabled — synthetic benchmarks will be skipped. Build with --features synthetic \
                     to enable them."
                );
            }
        }

        // Run real workload benchmarks
        if let Some(ref real_workload) = self.real_workload {
            println!("\nRunning real workload benchmarks...");
            let real_results = real_workload.run_all(&self.config.benchmark_config);
            all_results.extend(real_results);
        }

        println!("\n✅ Completed {} benchmarks\n", all_results.len());

        // Print results summary
        print_summary_table(&all_results);

        // Compare against baselines
        let mut comparisons = Vec::new();
        if self.config.enable_comparisons {
            println!("\n═══════════════════════════════════════════════════════════════");
            println!("Comparing against baselines...\n");

            for result in &all_results {
                let result_comparisons = self.baseline_registry.compare_to_all(result);
                if !result_comparisons.is_empty() {
                    println!("  {} vs baselines:", result.name);
                    for comp in &result_comparisons {
                        println!(
                            "    - {}: {:.2}x throughput",
                            comp.baseline_name, comp.throughput_improvement
                        );
                    }
                    comparisons.extend(result_comparisons);
                }
            }

            if !comparisons.is_empty() {
                print_comparison_report(&comparisons);
            }
        }

        // Analyze bottlenecks
        if self.config.enable_profiling {
            println!("\n═══════════════════════════════════════════════════════════════");
            println!("Analyzing bottlenecks...\n");
            self.bottleneck_analyzer.analyze();
        }

        // Export reports
        if let Some(ref output_dir) = self.config.output_dir {
            let path = Path::new(output_dir);
            println!("\n═══════════════════════════════════════════════════════════════");
            println!("Exporting reports to {}...", output_dir);

            if self.config.export_all {
                export_all_formats(&all_results, path)?;
            } else {
                // Just export JSON by default
                crate::reporting::save_report(
                    &all_results,
                    ReportFormat::JSON,
                    &path.join("results.json"),
                )?;
                println!("✅ Exported results.json");
            }
        }

        Ok(BenchmarkReport {
            results: all_results,
            comparisons,
        })
    }

    /// Run single benchmark by name
    pub fn run_benchmark(&mut self, name: &str) -> Result<BenchmarkResult, RullurError> {
        // This would run a specific benchmark
        // For now, just run all and filter
        let report = self.run_all()?;
        report
            .results
            .into_iter()
            .find(|r| r.name.contains(name))
            .ok_or_else(|| RullurError::Backend(format!("Benchmark '{}' not found", name)))
    }

    /// Get baseline registry for custom comparisons
    pub fn baseline_registry(&self) -> &BaselineRegistry {
        &self.baseline_registry
    }

    /// Get mutable access to bottleneck analyzer
    pub fn bottleneck_analyzer_mut(&mut self) -> &mut BottleneckAnalyzer {
        &mut self.bottleneck_analyzer
    }
}

/// Report containing benchmark results and comparisons
#[derive(Debug)]
pub struct BenchmarkReport {
    pub results: Vec<BenchmarkResult>,
    pub comparisons: Vec<crate::BenchmarkComparison>,
}

impl BenchmarkReport {
    /// Calculate aggregate metrics
    pub fn aggregate_metrics(&self) -> AggregateMetrics {
        if self.results.is_empty() {
            return AggregateMetrics::default();
        }

        let avg_ttft = self
            .results
            .iter()
            .map(|r| r.time_to_first_token_ms)
            .filter(|&v| v > 0.0)
            .sum::<f64>()
            / self.results.len() as f64;

        let avg_tpot = self
            .results
            .iter()
            .map(|r| r.time_per_output_token_ms)
            .filter(|&v| v > 0.0)
            .sum::<f64>()
            / self.results.len() as f64;

        let avg_throughput = self
            .results
            .iter()
            .map(|r| r.throughput_tokens_per_sec)
            .filter(|&v| v > 0.0)
            .sum::<f64>()
            / self.results.len() as f64;

        let avg_memory = self
            .results
            .iter()
            .map(|r| r.memory_usage_mb)
            .filter(|&v| v > 0.0)
            .sum::<f64>()
            / self.results.len() as f64;

        AggregateMetrics {
            avg_ttft_ms: avg_ttft,
            avg_tpot_ms: avg_tpot,
            avg_throughput_tok_s: avg_throughput,
            avg_memory_mb: avg_memory,
            num_benchmarks: self.results.len(),
        }
    }

    /// Print aggregate summary
    pub fn print_aggregate_summary(&self) {
        let metrics = self.aggregate_metrics();
        println!("\n╔════════════════════════════════════════════════════════════════╗");
        println!("║                AGGREGATE METRICS                               ║");
        println!("╚════════════════════════════════════════════════════════════════╝\n");
        println!("  Benchmarks Run: {}", metrics.num_benchmarks);
        println!("  Average TTFT: {:.2} ms", metrics.avg_ttft_ms);
        println!("  Average TPOT: {:.2} ms", metrics.avg_tpot_ms);
        println!(
            "  Average Throughput: {:.2} tokens/sec",
            metrics.avg_throughput_tok_s
        );
        println!("  Average Memory: {:.2} MB", metrics.avg_memory_mb);
        println!();
    }
}

/// Aggregate metrics across all benchmarks
#[derive(Debug, Clone, Default)]
pub struct AggregateMetrics {
    pub avg_ttft_ms: f64,
    pub avg_tpot_ms: f64,
    pub avg_throughput_tok_s: f64,
    pub avg_memory_mb: f64,
    pub num_benchmarks: usize,
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_benchmark_runner() {
        let config = RunnerConfig {
            benchmark_config: BenchmarkConfig {
                warmup_iterations: 1,
                iterations: 2,
                input_length: 64,
                output_length: 32,
                batch_size: 1,
                backend: "cpu".to_string(),
            },
            enable_profiling: false,
            enable_real_workloads: true,
            enable_comparisons: false,
            output_dir: None,
            export_all: false,
            enable_synthetic_simulated: false,
        };

        let mut runner = BenchmarkRunner::new(config).unwrap();
        let report = runner.run_all().unwrap();

        // Real-workload bench provides results; synthetic suite is opt-in and stays off here.
        assert!(!report.results.is_empty());
    }

    #[test]
    fn test_aggregate_metrics() {
        let results = vec![
            BenchmarkResult {
                name: "test1".to_string(),
                config: BenchmarkConfig::default(),
                time_to_first_token_ms: 10.0,
                time_per_output_token_ms: 5.0,
                total_latency_ms: 100.0,
                throughput_tokens_per_sec: 200.0,
                memory_usage_mb: 100.0,
                latency_std_dev_ms: 1.0,
            },
            BenchmarkResult {
                name: "test2".to_string(),
                config: BenchmarkConfig::default(),
                time_to_first_token_ms: 20.0,
                time_per_output_token_ms: 10.0,
                total_latency_ms: 200.0,
                throughput_tokens_per_sec: 100.0,
                memory_usage_mb: 200.0,
                latency_std_dev_ms: 2.0,
            },
        ];

        let report = BenchmarkReport {
            results,
            comparisons: vec![],
        };

        let metrics = report.aggregate_metrics();
        assert_eq!(metrics.num_benchmarks, 2);
        assert_eq!(metrics.avg_ttft_ms, 15.0);
        assert_eq!(metrics.avg_tpot_ms, 7.5);
    }
}
