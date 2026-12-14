//! Multi-model benchmarking
//!
//! Measures the performance when serving multiple models concurrently.
//! This is critical for evaluating Aegaeon-style multi-model serving.
//!
//! Key metrics:
//! - GPU utilization with N models
//! - Model switching overhead
//! - Aggregate throughput
//! - Memory efficiency

// Used only by the `synthetic` suite below.
#[cfg(feature = "synthetic")]
use crate::metrics::Statistics;
#[cfg(feature = "synthetic")]
use crate::{BenchmarkConfig, BenchmarkResult};
#[cfg(feature = "synthetic")]
use rullur_core::RullurError;
#[cfg(feature = "synthetic")]
use std::time::Instant;

/// Multi-model benchmark suite (legacy, synthetic).
///
/// Uses `sleep` to simulate timing — gated behind the `synthetic` feature.
#[cfg(feature = "synthetic")]
pub struct MultiModelBench {
    // Configuration for multi-model scenarios
}

#[cfg(feature = "synthetic")]
impl MultiModelBench {
    pub fn new() -> Self {
        Self {}
    }

    /// Run all multi-model benchmarks
    pub fn run_all(&self, config: &BenchmarkConfig) -> Vec<BenchmarkResult> {
        let mut results = Vec::new();

        // Benchmark 2 models
        if let Ok(result) = self.benchmark_n_models(config, 2) {
            results.push(result);
        }

        // Benchmark 4 models
        if let Ok(result) = self.benchmark_n_models(config, 4) {
            results.push(result);
        }

        // Benchmark 8 models
        if let Ok(result) = self.benchmark_n_models(config, 8) {
            results.push(result);
        }

        // Benchmark model switching overhead
        if let Ok(result) = self.benchmark_switching_overhead(config) {
            results.push(result);
        }

        results
    }

    /// Benchmark serving N models concurrently
    pub fn benchmark_n_models(
        &self,
        config: &BenchmarkConfig,
        num_models: usize,
    ) -> Result<BenchmarkResult, RullurError> {
        println!("  Benchmarking {} models concurrently...", num_models);

        let mut throughputs = Vec::new();
        let mut latencies = Vec::new();
        let mut memory_usages = Vec::new();

        // Warmup
        for _ in 0..config.warmup_iterations {
            let _ = self.run_multi_model_iteration(config, num_models);
        }

        // Measured runs
        for _ in 0..config.iterations {
            let start = Instant::now();
            let (throughput, memory) = self.run_multi_model_iteration(config, num_models)?;
            let latency = start.elapsed().as_secs_f64() * 1000.0;

            throughputs.push(throughput);
            latencies.push(latency);
            memory_usages.push(memory);
        }

        let throughput_stats = Statistics::new(throughputs);
        let latency_stats = Statistics::new(latencies);
        let memory_stats = Statistics::new(memory_usages);

        // Calculate aggregate metrics
        let total_tokens = config.output_length * num_models;
        let avg_latency = latency_stats.mean();

        Ok(BenchmarkResult {
            name: format!("multi_model_n{}_batch{}", num_models, config.batch_size),
            config: config.clone(),
            time_to_first_token_ms: avg_latency / num_models as f64,
            time_per_output_token_ms: avg_latency / total_tokens as f64,
            total_latency_ms: avg_latency,
            throughput_tokens_per_sec: throughput_stats.mean(),
            memory_usage_mb: memory_stats.mean(),
            latency_std_dev_ms: latency_stats.std_dev(),
        })
    }

    /// Benchmark model switching overhead
    pub fn benchmark_switching_overhead(
        &self,
        config: &BenchmarkConfig,
    ) -> Result<BenchmarkResult, RullurError> {
        println!("  Benchmarking model switching overhead...");

        let mut switch_times = Vec::new();

        // Warmup
        for _ in 0..config.warmup_iterations {
            let _ = self.measure_switch_time();
        }

        // Measured runs
        for _ in 0..config.iterations {
            let switch_time = self.measure_switch_time()?;
            switch_times.push(switch_time);
        }

        let switch_stats = Statistics::new(switch_times);

        Ok(BenchmarkResult {
            name: "model_switching_overhead".to_string(),
            config: config.clone(),
            time_to_first_token_ms: switch_stats.mean(),
            time_per_output_token_ms: 0.0,
            total_latency_ms: switch_stats.mean(),
            throughput_tokens_per_sec: 0.0,
            memory_usage_mb: 0.0,
            latency_std_dev_ms: switch_stats.std_dev(),
        })
    }

    /// Benchmark memory efficiency with shared components
    pub fn benchmark_memory_sharing(
        &self,
        config: &BenchmarkConfig,
        num_models: usize,
    ) -> Result<BenchmarkResult, RullurError> {
        println!(
            "  Benchmarking memory sharing with {} models...",
            num_models
        );

        // Measure memory with independent models
        let independent_memory = self.measure_independent_memory(num_models)?;

        // Measure memory with shared components (graph templates, kernels)
        let shared_memory = self.measure_shared_memory(num_models)?;

        let memory_ratio = shared_memory / independent_memory;
        let memory_savings = (1.0 - memory_ratio) * 100.0;

        println!(
            "    Independent: {:.1} MB, Shared: {:.1} MB, Savings: {:.1}%",
            independent_memory, shared_memory, memory_savings
        );

        Ok(BenchmarkResult {
            name: format!("memory_sharing_n{}", num_models),
            config: config.clone(),
            time_to_first_token_ms: 0.0,
            time_per_output_token_ms: 0.0,
            total_latency_ms: 0.0,
            throughput_tokens_per_sec: 0.0,
            memory_usage_mb: shared_memory,
            latency_std_dev_ms: 0.0,
        })
    }

    // Helper methods

    fn run_multi_model_iteration(
        &self,
        config: &BenchmarkConfig,
        num_models: usize,
    ) -> Result<(f64, f64), RullurError> {
        // Mock implementation
        // In real implementation, this would:
        // 1. Load N models
        // 2. Process requests round-robin across models
        // 3. Measure aggregate throughput and memory

        let delay_per_model = 50u64; // microseconds
        std::thread::sleep(std::time::Duration::from_micros(
            delay_per_model * num_models as u64 * config.output_length as u64,
        ));

        let throughput = (num_models * config.output_length) as f64 * 1000.0
            / (delay_per_model as usize * num_models * config.output_length) as f64;

        // Memory scales sub-linearly due to sharing
        let memory_per_model = 100.0; // MB
        let sharing_factor = 0.7; // 30% sharing benefit
        let total_memory = memory_per_model * (1.0 + (num_models - 1) as f64 * sharing_factor);

        Ok((throughput, total_memory))
    }

    fn measure_switch_time(&self) -> Result<f64, RullurError> {
        // Mock implementation
        // In real implementation, this would:
        // 1. Switch from model A to model B
        // 2. Measure the switching overhead
        // Target: 3-5% overhead (Aegaeon baseline)

        std::thread::sleep(std::time::Duration::from_micros(10));
        Ok(0.01) // 0.01 ms = 10 microseconds
    }

    fn measure_independent_memory(&self, num_models: usize) -> Result<f64, RullurError> {
        // Mock: Each model loads everything independently
        let memory_per_model = 100.0; // MB
        Ok(memory_per_model * num_models as f64)
    }

    fn measure_shared_memory(&self, num_models: usize) -> Result<f64, RullurError> {
        // Mock: Models share graph templates and kernels
        // Aegaeon achieves 97% overhead reduction
        let base_memory = 100.0; // MB for first model
        let incremental_per_model = 3.0; // MB for each additional model (3% of base)
        Ok(base_memory + incremental_per_model * (num_models - 1) as f64)
    }
}

#[cfg(feature = "synthetic")]
impl Default for MultiModelBench {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
#[cfg(all(test, feature = "synthetic"))]
mod tests {
    use super::*;

    #[test]
    fn test_benchmark_n_models() {
        let bench = MultiModelBench::new();
        let config = BenchmarkConfig {
            warmup_iterations: 2,
            iterations: 5,
            input_length: 128,
            output_length: 32,
            batch_size: 1,
            backend: "cpu".to_string(),
        };

        let result = bench.benchmark_n_models(&config, 4).unwrap();
        assert!(result.throughput_tokens_per_sec > 0.0);
        assert!(result.memory_usage_mb > 0.0);
    }

    #[test]
    fn test_benchmark_switching_overhead() {
        let bench = MultiModelBench::new();
        let config = BenchmarkConfig {
            warmup_iterations: 2,
            iterations: 5,
            input_length: 128,
            output_length: 32,
            batch_size: 1,
            backend: "cpu".to_string(),
        };

        let result = bench.benchmark_switching_overhead(&config).unwrap();
        assert!(result.time_to_first_token_ms > 0.0);
    }

    #[test]
    fn test_memory_sharing_benefit() {
        let bench = MultiModelBench::new();
        let num_models = 8;

        let independent = bench.measure_independent_memory(num_models).unwrap();
        let shared = bench.measure_shared_memory(num_models).unwrap();

        // Shared memory should be significantly less than independent
        assert!(shared < independent);

        // Should achieve significant savings (> 50%)
        let savings_ratio = (independent - shared) / independent;
        assert!(savings_ratio > 0.5);
    }
}
