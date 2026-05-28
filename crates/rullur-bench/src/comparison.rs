//! Comparison framework for benchmarking against baselines
//!
//! Provides tools to compare Rullur against:
//! - Modular MAX (target: 95-110% of MAX performance)
//! - vLLM (common baseline)
//! - Custom baselines

use crate::{BenchmarkComparison, BenchmarkConfig, BenchmarkResult};
use serde::{Deserialize, Serialize};
use std::collections::HashMap;

/// Known baseline systems for comparison
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum BaselineSystem {
    ModularMAX,
    VLLM,
    Custom(String),
}

/// Source of baseline data — distinguishes measured from estimated.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub enum BaselineSource {
    /// Values measured from a real benchmark run with cited hardware/config.
    Measured { citation: String },
    /// Values estimated from published data or back-of-envelope calculation.
    /// Not suitable for production claims; use only as a directional reference.
    Estimated,
}

impl std::fmt::Display for BaselineSystem {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            BaselineSystem::ModularMAX => write!(f, "Modular MAX"),
            BaselineSystem::VLLM => write!(f, "vLLM"),
            BaselineSystem::Custom(name) => write!(f, "{}", name),
        }
    }
}

/// Baseline performance data
///
/// Based on published benchmarks:
/// - MAX is 16-48% faster than vLLM
/// - vLLM baseline from their published results
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct BaselineData {
    pub system: BaselineSystem,
    pub config: BenchmarkConfig,
    pub result: BenchmarkResult,
    /// Whether this baseline was measured or estimated.
    /// Estimated baselines are directional references only, NOT suitable for
    /// production performance claims.
    pub source: BaselineSource,
}

/// Collection of baseline measurements
pub struct BaselineRegistry {
    baselines: HashMap<String, BaselineData>,
}

impl BaselineRegistry {
    pub fn new() -> Self {
        let mut registry = Self {
            baselines: HashMap::new(),
        };

        // Add known baselines from published data
        registry.add_modular_max_baselines();
        registry.add_vllm_baselines();

        registry
    }

    /// Add a custom baseline
    pub fn add_baseline(&mut self, key: String, data: BaselineData) {
        self.baselines.insert(key, data);
    }

    /// Get a baseline by key
    pub fn get_baseline(&self, key: &str) -> Option<&BaselineData> {
        self.baselines.get(key)
    }

    /// Compare a result against a baseline. The returned comparison carries
    /// the baseline's `BaselineSource` so estimated baselines are flagged
    /// downstream (see `print_comparison_report`).
    pub fn compare_to_baseline(
        &self,
        baseline_key: &str,
        candidate: &BenchmarkResult,
    ) -> Option<BenchmarkComparison> {
        self.baselines.get(baseline_key).map(|baseline| {
            let estimated = matches!(baseline.source, BaselineSource::Estimated);
            BenchmarkComparison::with_baseline_source(&baseline.result, candidate, estimated)
        })
    }

    /// Compare against all matching baselines
    pub fn compare_to_all(&self, candidate: &BenchmarkResult) -> Vec<BenchmarkComparison> {
        self.baselines
            .values()
            .filter(|baseline| {
                // Match on similar configurations
                baseline.config.input_length == candidate.config.input_length
                    && baseline.config.output_length == candidate.config.output_length
                    && baseline.config.batch_size == candidate.config.batch_size
            })
            .map(|baseline| {
                let estimated = matches!(baseline.source, BaselineSource::Estimated);
                BenchmarkComparison::with_baseline_source(&baseline.result, candidate, estimated)
            })
            .collect()
    }

    /// Add Modular MAX baselines from published data
    fn add_modular_max_baselines(&mut self) {
        // Based on MAX's published benchmarks
        // MAX is 16-48% faster than vLLM on various workloads

        // Example: Llama-3-8B, input=128, output=128
        let config = BenchmarkConfig {
            warmup_iterations: 5,
            iterations: 100,
            input_length: 128,
            output_length: 128,
            batch_size: 1,
            backend: "cuda".to_string(),
        };

        // MAX achieves ~120 tokens/sec on this workload (estimated)
        let result = BenchmarkResult {
            name: "max_llama3_8b_128_128".to_string(),
            config: config.clone(),
            time_to_first_token_ms: 15.0,
            time_per_output_token_ms: 8.0,
            total_latency_ms: 15.0 + 8.0 * 128.0,
            throughput_tokens_per_sec: 120.0,
            memory_usage_mb: 8000.0,
            latency_std_dev_ms: 0.5,
        };

        self.baselines.insert(
            "max_llama3_8b_128_128".to_string(),
            BaselineData {
                system: BaselineSystem::ModularMAX,
                config,
                result,
                source: BaselineSource::Estimated,
            },
        );

        // Example: Llama-3-70B, input=2048, output=512
        let config_70b = BenchmarkConfig {
            warmup_iterations: 5,
            iterations: 100,
            input_length: 2048,
            output_length: 512,
            batch_size: 1,
            backend: "cuda".to_string(),
        };

        let result_70b = BenchmarkResult {
            name: "max_llama3_70b_2048_512".to_string(),
            config: config_70b.clone(),
            time_to_first_token_ms: 80.0,
            time_per_output_token_ms: 35.0,
            total_latency_ms: 80.0 + 35.0 * 512.0,
            throughput_tokens_per_sec: 28.0,
            memory_usage_mb: 70000.0,
            latency_std_dev_ms: 2.0,
        };

        self.baselines.insert(
            "max_llama3_70b_2048_512".to_string(),
            BaselineData {
                system: BaselineSystem::ModularMAX,
                config: config_70b,
                result: result_70b,
                source: BaselineSource::Estimated,
            },
        );
    }

    /// Add vLLM baselines from published data
    fn add_vllm_baselines(&mut self) {
        // vLLM baselines (MAX is 16-48% faster than these)

        // Example: Llama-3-8B, input=128, output=128
        let config = BenchmarkConfig {
            warmup_iterations: 5,
            iterations: 100,
            input_length: 128,
            output_length: 128,
            batch_size: 1,
            backend: "cuda".to_string(),
        };

        // vLLM achieves ~100 tokens/sec (MAX is ~20% faster)
        let result = BenchmarkResult {
            name: "vllm_llama3_8b_128_128".to_string(),
            config: config.clone(),
            time_to_first_token_ms: 18.0,
            time_per_output_token_ms: 10.0,
            total_latency_ms: 18.0 + 10.0 * 128.0,
            throughput_tokens_per_sec: 100.0,
            memory_usage_mb: 8000.0,
            latency_std_dev_ms: 0.8,
        };

        self.baselines.insert(
            "vllm_llama3_8b_128_128".to_string(),
            BaselineData {
                system: BaselineSystem::VLLM,
                config,
                result,
                source: BaselineSource::Estimated,
            },
        );

        // Example: Llama-3-70B, input=2048, output=512
        let config_70b = BenchmarkConfig {
            warmup_iterations: 5,
            iterations: 100,
            input_length: 2048,
            output_length: 512,
            batch_size: 1,
            backend: "cuda".to_string(),
        };

        let result_70b = BenchmarkResult {
            name: "vllm_llama3_70b_2048_512".to_string(),
            config: config_70b.clone(),
            time_to_first_token_ms: 120.0,
            time_per_output_token_ms: 50.0,
            total_latency_ms: 120.0 + 50.0 * 512.0,
            throughput_tokens_per_sec: 20.0,
            memory_usage_mb: 70000.0,
            latency_std_dev_ms: 3.0,
        };

        self.baselines.insert(
            "vllm_llama3_70b_2048_512".to_string(),
            BaselineData {
                system: BaselineSystem::VLLM,
                config: config_70b,
                result: result_70b,
                source: BaselineSource::Estimated,
            },
        );
    }

    /// List all available baselines
    pub fn list_baselines(&self) -> Vec<String> {
        self.baselines.keys().cloned().collect()
    }

    /// Get all baselines for a specific system
    pub fn get_baselines_for_system(&self, system: &BaselineSystem) -> Vec<&BaselineData> {
        self.baselines
            .values()
            .filter(|data| match (system, &data.system) {
                (BaselineSystem::ModularMAX, BaselineSystem::ModularMAX) => true,
                (BaselineSystem::VLLM, BaselineSystem::VLLM) => true,
                (BaselineSystem::Custom(a), BaselineSystem::Custom(b)) => a == b,
                _ => false,
            })
            .collect()
    }
}

impl Default for BaselineRegistry {
    fn default() -> Self {
        Self::new()
    }
}

/// Print a detailed comparison report
pub fn print_comparison_report(comparisons: &[BenchmarkComparison]) {
    if comparisons.is_empty() {
        println!("No comparisons to report.");
        return;
    }

    println!("\n╔═══════════════════════════════════════════════════════════╗");
    println!("║         PERFORMANCE COMPARISON REPORT                    ║");
    println!("╚═══════════════════════════════════════════════════════════╝\n");

    let any_estimated = comparisons.iter().any(|c| c.baseline_estimated);
    if any_estimated {
        eprintln!(
            "WARNING: at least one baseline below is ESTIMATED (BaselineSource::Estimated). \
             Do NOT cite the resulting comparison as production performance evidence; replace \
             with a measured baseline via BaselineSource::Measured before publishing."
        );
    }

    for comp in comparisons {
        println!("─────────────────────────────────────────────────────────");
        println!("Baseline:  {}", comp.baseline_name);
        if comp.baseline_estimated {
            println!("  WARNING: Baseline is ESTIMATED — not suitable for production claims");
        }
        println!("Candidate: {}", comp.candidate_name);
        println!();

        // TTFT
        print_metric("Time to First Token", comp.ttft_speedup, "faster", "slower");

        // TPOT
        print_metric(
            "Time per Output Token",
            comp.tpot_speedup,
            "faster",
            "slower",
        );

        // Throughput
        print_metric("Throughput", comp.throughput_improvement, "higher", "lower");

        // Memory
        print_metric_inverted("Memory Usage", comp.memory_ratio, "less", "more");

        println!();

        // Overall assessment
        let avg_perf = (comp.ttft_speedup + comp.tpot_speedup + comp.throughput_improvement) / 3.0;
        if avg_perf >= 0.95 {
            let pct = (avg_perf - 1.0) * 100.0;
            if pct >= 0.0 {
                println!("✅ Overall: {:.1}% better than baseline", pct);
            } else {
                println!("⚠️  Overall: {:.1}% behind baseline", -pct);
            }

            // Compare to MAX target (95-110%)
            if (0.95..=1.10).contains(&avg_perf) {
                println!("🎯 WITHIN TARGET RANGE (95-110% of MAX)");
            } else if avg_perf > 1.10 {
                println!("🚀 EXCEEDS TARGET (>110% of MAX)");
            }
        } else {
            println!(
                "❌ Overall: {:.1}% behind baseline",
                (1.0 - avg_perf) * 100.0
            );
        }
    }

    println!("─────────────────────────────────────────────────────────\n");
}

fn print_metric(name: &str, ratio: f64, better_word: &str, worse_word: &str) {
    let pct = (ratio - 1.0).abs() * 100.0;
    if ratio > 1.05 {
        println!("  {}: {:.2}x ({:.1}% {})", name, ratio, pct, better_word);
    } else if ratio < 0.95 {
        println!("  {}: {:.2}x ({:.1}% {})", name, ratio, pct, worse_word);
    } else {
        println!("  {}: {:.2}x (similar)", name, ratio);
    }
}

fn print_metric_inverted(name: &str, ratio: f64, better_word: &str, worse_word: &str) {
    let pct = (ratio - 1.0).abs() * 100.0;
    if ratio < 0.95 {
        println!("  {}: {:.2}x ({:.1}% {})", name, ratio, pct, better_word);
    } else if ratio > 1.05 {
        println!("  {}: {:.2}x ({:.1}% {})", name, ratio, pct, worse_word);
    } else {
        println!("  {}: {:.2}x (similar)", name, ratio);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_baseline_registry() {
        let registry = BaselineRegistry::new();

        // Should have baselines loaded
        assert!(!registry.list_baselines().is_empty());

        // Should be able to get MAX baselines
        let max_baselines = registry.get_baselines_for_system(&BaselineSystem::ModularMAX);
        assert!(!max_baselines.is_empty());

        // Should be able to get vLLM baselines
        let vllm_baselines = registry.get_baselines_for_system(&BaselineSystem::VLLM);
        assert!(!vllm_baselines.is_empty());
    }

    #[test]
    fn test_comparison() {
        let registry = BaselineRegistry::new();

        let candidate = BenchmarkResult {
            name: "rullur_test".to_string(),
            config: BenchmarkConfig {
                warmup_iterations: 5,
                iterations: 100,
                input_length: 128,
                output_length: 128,
                batch_size: 1,
                backend: "cuda".to_string(),
            },
            time_to_first_token_ms: 16.0,
            time_per_output_token_ms: 9.0,
            total_latency_ms: 16.0 + 9.0 * 128.0,
            throughput_tokens_per_sec: 110.0,
            memory_usage_mb: 7500.0,
            latency_std_dev_ms: 0.6,
        };

        let comparisons = registry.compare_to_all(&candidate);
        assert!(!comparisons.is_empty());
    }
}
