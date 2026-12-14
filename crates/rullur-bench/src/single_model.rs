//! Single-model benchmarking
//!
//! Measures the performance of individual models in isolation.
//! Key metrics:
//! - Time to First Token (TTFT)
//! - Time Per Output Token (TPOT)
//! - Throughput (tokens/sec)
//! - Memory usage
//!
//! # Synthetic vs Real benchmarks
//!
//! The original `SingleModelBench` uses `sleep`-based synthetic timing and is
//! **deprecated** for production claims. Use `RealBenchmarkRunner` (behind the
//! `serving` feature) to measure a live rullur server via HTTP.

// Used by the feature-gated `synthetic` and `serving` code below.
#[cfg(feature = "synthetic")]
use crate::metrics::{MetricsCollector, Statistics};
#[cfg(any(feature = "synthetic", feature = "serving"))]
use crate::{BenchmarkConfig, BenchmarkResult};
#[cfg(feature = "synthetic")]
use rullur_core::RullurError;
#[cfg(feature = "synthetic")]
use std::time::Instant;

/// Single-model benchmark suite (legacy, synthetic).
///
/// **Deprecated for production claims.** The iteration helpers use `sleep`
/// to simulate prefill/decode timing and mock memory usage. This struct is
/// gated behind the `synthetic` Cargo feature (default off) — enable with
/// `--features synthetic` for backward-compat smoke tests only.
///
/// For real measurements against a live server, use [`RealBenchmarkRunner`]
/// with the `serving` feature.
#[cfg(feature = "synthetic")]
#[deprecated(
    since = "0.2.0",
    note = "Use RealBenchmarkRunner with the `serving` feature for production benchmarks"
)]
pub struct SingleModelBench {
    // Configuration for various model sizes
}

#[cfg(feature = "synthetic")]
#[allow(deprecated)]
impl SingleModelBench {
    pub fn new() -> Self {
        Self {}
    }

    /// Run all single-model benchmarks
    pub fn run_all(&self, config: &BenchmarkConfig) -> Vec<BenchmarkResult> {
        let mut results = Vec::new();

        // Benchmark prefill (prompt processing)
        if let Ok(result) = self.benchmark_prefill(config) {
            results.push(result);
        }

        // Benchmark decode (token generation)
        if let Ok(result) = self.benchmark_decode(config) {
            results.push(result);
        }

        // Benchmark end-to-end
        if let Ok(result) = self.benchmark_end_to_end(config) {
            results.push(result);
        }

        results
    }

    /// Benchmark prefill phase (prompt processing)
    pub fn benchmark_prefill(
        &self,
        config: &BenchmarkConfig,
    ) -> Result<BenchmarkResult, RullurError> {
        println!("  Benchmarking prefill phase...");

        let mut latencies = Vec::new();
        let mut memory_usages = Vec::new();

        // Warmup
        for _ in 0..config.warmup_iterations {
            let _ = self.run_prefill_iteration(config);
        }

        // Measured runs
        for _ in 0..config.iterations {
            let start = Instant::now();
            let memory = self.run_prefill_iteration(config)?;
            let latency = start.elapsed().as_secs_f64() * 1000.0;

            latencies.push(latency);
            memory_usages.push(memory);
        }

        let latency_stats = Statistics::new(latencies);
        let memory_stats = Statistics::new(memory_usages);

        Ok(BenchmarkResult {
            name: format!(
                "prefill_seq{}_batch{}",
                config.input_length, config.batch_size
            ),
            config: config.clone(),
            time_to_first_token_ms: latency_stats.mean(),
            time_per_output_token_ms: 0.0,
            total_latency_ms: latency_stats.mean(),
            throughput_tokens_per_sec: (config.input_length as f64 * 1000.0) / latency_stats.mean(),
            memory_usage_mb: memory_stats.mean(),
            latency_std_dev_ms: latency_stats.std_dev(),
        })
    }

    /// Benchmark decode phase (token generation)
    pub fn benchmark_decode(
        &self,
        config: &BenchmarkConfig,
    ) -> Result<BenchmarkResult, RullurError> {
        println!("  Benchmarking decode phase...");

        let mut latencies = Vec::new();
        let mut memory_usages = Vec::new();

        // Warmup
        for _ in 0..config.warmup_iterations {
            let _ = self.run_decode_iteration(config);
        }

        // Measured runs
        for _ in 0..config.iterations {
            let start = Instant::now();
            let memory = self.run_decode_iteration(config)?;
            let latency = start.elapsed().as_secs_f64() * 1000.0;

            latencies.push(latency);
            memory_usages.push(memory);
        }

        let latency_stats = Statistics::new(latencies);
        let memory_stats = Statistics::new(memory_usages);

        Ok(BenchmarkResult {
            name: format!(
                "decode_seq{}_batch{}",
                config.input_length, config.batch_size
            ),
            config: config.clone(),
            time_to_first_token_ms: 0.0,
            time_per_output_token_ms: latency_stats.mean(),
            total_latency_ms: latency_stats.mean() * config.output_length as f64,
            throughput_tokens_per_sec: 1000.0 / latency_stats.mean(),
            memory_usage_mb: memory_stats.mean(),
            latency_std_dev_ms: latency_stats.std_dev(),
        })
    }

    /// Benchmark end-to-end inference (prefill + decode)
    ///
    /// **Deprecated:** This method uses synthetic `sleep`-based timing and
    /// mock memory usage. Use `RealBenchmarkRunner::run_scenario` for real
    /// measurements.
    #[deprecated(
        since = "0.2.0",
        note = "Uses synthetic sleep-based timing. Use RealBenchmarkRunner for real measurements."
    )]
    pub fn benchmark_end_to_end(
        &self,
        config: &BenchmarkConfig,
    ) -> Result<BenchmarkResult, RullurError> {
        println!(
            "  Benchmarking end-to-end (SYNTHETIC - use RealBenchmarkRunner for production)..."
        );

        let mut ttft_values = Vec::new();
        let mut tpot_values = Vec::new();
        let mut total_latencies = Vec::new();
        let mut memory_usages = Vec::new();

        // Warmup
        for _ in 0..config.warmup_iterations {
            let _ = self.run_end_to_end_iteration(config);
        }

        // Measured runs
        for _ in 0..config.iterations {
            let mut collector = MetricsCollector::new();

            // Simulate prefill (SYNTHETIC)
            std::thread::sleep(std::time::Duration::from_micros(100));
            collector.record_first_token();

            // Simulate decode (SYNTHETIC)
            for _ in 0..config.output_length {
                std::thread::sleep(std::time::Duration::from_micros(50));
                collector.record_token();
            }

            // Mock memory usage (SYNTHETIC)
            collector.record_memory(1024 * 1024 * 100); // 100 MB

            ttft_values.push(collector.time_to_first_token_ms());
            tpot_values.push(collector.time_per_output_token_ms());
            total_latencies.push(collector.total_latency_ms());
            memory_usages.push(collector.avg_memory_mb());
        }

        let ttft_stats = Statistics::new(ttft_values);
        let tpot_stats = Statistics::new(tpot_values);
        let latency_stats = Statistics::new(total_latencies);
        let memory_stats = Statistics::new(memory_usages);

        Ok(BenchmarkResult {
            name: format!(
                "e2e_in{}_out{}_batch{}",
                config.input_length, config.output_length, config.batch_size
            ),
            config: config.clone(),
            time_to_first_token_ms: ttft_stats.mean(),
            time_per_output_token_ms: tpot_stats.mean(),
            total_latency_ms: latency_stats.mean(),
            throughput_tokens_per_sec: (config.output_length as f64 * 1000.0)
                / latency_stats.mean(),
            memory_usage_mb: memory_stats.mean(),
            latency_std_dev_ms: latency_stats.std_dev(),
        })
    }

    // Helper methods for running iterations (SYNTHETIC - deprecated)
    //
    // These methods use `sleep` to simulate timing and return mock memory
    // values. They are NOT suitable for production benchmark claims.

    /// Run a single prefill iteration (SYNTHETIC).
    #[deprecated(
        since = "0.2.0",
        note = "Synthetic timing. Use RealBenchmarkRunner for real measurements."
    )]
    fn run_prefill_iteration(&self, _config: &BenchmarkConfig) -> Result<f64, RullurError> {
        // Mock implementation using sleep to simulate timing.
        // In real implementation, this would:
        // 1. Create input tensors of shape [batch_size, input_length]
        // 2. Run forward pass through the model
        // 3. Measure memory usage
        std::thread::sleep(std::time::Duration::from_micros(100));
        Ok(100.0) // 100 MB mock memory usage
    }

    /// Run a single decode iteration (SYNTHETIC).
    #[deprecated(
        since = "0.2.0",
        note = "Synthetic timing. Use RealBenchmarkRunner for real measurements."
    )]
    fn run_decode_iteration(&self, _config: &BenchmarkConfig) -> Result<f64, RullurError> {
        // Mock implementation using sleep to simulate timing.
        // In real implementation, this would:
        // 1. Run single token generation with KV cache
        // 2. Measure memory usage
        std::thread::sleep(std::time::Duration::from_micros(50));
        Ok(100.0) // 100 MB mock memory usage
    }

    /// Run a single end-to-end iteration (SYNTHETIC).
    #[deprecated(
        since = "0.2.0",
        note = "Synthetic timing. Use RealBenchmarkRunner for real measurements."
    )]
    fn run_end_to_end_iteration(&self, config: &BenchmarkConfig) -> Result<f64, RullurError> {
        // Mock implementation using sleep to simulate timing.
        // In real implementation, this would:
        // 1. Run prefill
        // 2. Run decode for output_length tokens
        // 3. Measure total memory usage
        std::thread::sleep(std::time::Duration::from_micros(
            100 + 50 * config.output_length as u64,
        ));
        Ok(100.0) // 100 MB mock memory usage
    }
}

#[cfg(feature = "synthetic")]
#[allow(deprecated)]
impl Default for SingleModelBench {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(feature = "serving")]
use crate::output_schema::{ScenarioConfig, ScenarioResult, ServingBenchmarkRunner};

/// Real benchmark runner that measures a live rullur server over HTTP.
///
/// This runner sends real HTTP requests to a running rullur server endpoint,
/// measures TTFT from streaming responses, TPOT from inter-token timing, and
/// e2e latency from non-streaming requests. It does NOT start a server —
/// that is the responsibility of the test infrastructure.
///
/// Requires the `serving` feature to be enabled.
///
/// # Example
///
/// ```rust,ignore
/// use rullur_bench::single_model::RealBenchmarkRunner;
/// use rullur_bench::output_schema::ScenarioConfig;
///
/// #[tokio::main]
/// async fn main() {
///     let runner = RealBenchmarkRunner::new("http://localhost:8080".to_string());
///     let scenario = ScenarioConfig::new("my-model", 128, 32);
///     let result = runner.run_scenario(&scenario).await.unwrap();
///     println!("TTFT p50: {} ms", result.ttft.p50_ms);
/// }
/// ```
#[cfg(feature = "serving")]
pub struct RealBenchmarkRunner {
    inner: ServingBenchmarkRunner,
}

#[cfg(feature = "serving")]
impl RealBenchmarkRunner {
    /// Create a new runner targeting a live server.
    ///
    /// The server must already be running at the given URL with the
    /// `/v1/completions` and `/v1/completions/stream` endpoints available.
    pub fn new(server_url: String) -> Self {
        Self {
            inner: ServingBenchmarkRunner::new(server_url),
        }
    }

    /// Set number of warmup requests (not measured).
    pub fn with_warmup(mut self, count: usize) -> Self {
        self.inner = self.inner.with_warmup(count);
        self
    }

    /// Set number of measured requests per scenario.
    pub fn with_measured_requests(mut self, count: usize) -> Self {
        self.inner = self.inner.with_measured_requests(count);
        self
    }

    /// Set request timeout in seconds.
    pub fn with_timeout(mut self, secs: u64) -> Self {
        self.inner = self.inner.with_timeout(secs);
        self
    }

    /// Get the server URL.
    pub fn server_url(&self) -> &str {
        self.inner.server_url()
    }

    /// Check that the target server is healthy.
    pub async fn check_health(&self) -> Result<bool, String> {
        self.inner.check_health().await
    }

    /// Run a benchmark scenario against the live server.
    ///
    /// Sends streaming completion requests to measure TTFT and TPOT, and
    /// non-streaming requests to measure e2e latency. Returns a
    /// [`ScenarioResult`] with percentile metrics and throughput.
    pub async fn run_scenario(&self, config: &ScenarioConfig) -> Result<ScenarioResult, String> {
        self.inner.run_scenario(config).await
    }

    /// Run multiple scenarios and return all results.
    pub async fn run_scenarios(
        &self,
        scenarios: &[ScenarioConfig],
    ) -> Vec<Result<ScenarioResult, String>> {
        let mut results = Vec::with_capacity(scenarios.len());
        for scenario in scenarios {
            results.push(self.run_scenario(scenario).await);
        }
        results
    }

    /// Convert a [`ScenarioResult`] to a legacy [`BenchmarkResult`] for
    /// compatibility with existing comparison tooling.
    pub fn scenario_to_benchmark_result(
        scenario: &ScenarioResult,
        config: &BenchmarkConfig,
        name: &str,
    ) -> BenchmarkResult {
        BenchmarkResult {
            name: name.to_string(),
            config: config.clone(),
            time_to_first_token_ms: scenario.ttft.p50_ms,
            time_per_output_token_ms: scenario.tpot.p50_ms,
            total_latency_ms: scenario.e2e_latency.p50_ms,
            throughput_tokens_per_sec: scenario.output_tokens_per_second,
            memory_usage_mb: scenario.gpu_memory_mb,
            latency_std_dev_ms: 0.0, // Not directly available from percentiles
        }
    }
}

#[cfg(test)]
#[cfg(all(test, feature = "synthetic"))]
mod tests {
    use super::*;

    #[allow(deprecated)]
    #[test]
    fn test_benchmark_prefill() {
        let bench = SingleModelBench::new();
        let config = BenchmarkConfig {
            warmup_iterations: 2,
            iterations: 5,
            input_length: 128,
            output_length: 32,
            batch_size: 1,
            backend: "cpu".to_string(),
        };

        let result = bench.benchmark_prefill(&config).unwrap();
        assert!(result.time_to_first_token_ms > 0.0);
        assert!(result.throughput_tokens_per_sec > 0.0);
    }

    #[allow(deprecated)]
    #[test]
    fn test_benchmark_decode() {
        let bench = SingleModelBench::new();
        let config = BenchmarkConfig {
            warmup_iterations: 2,
            iterations: 5,
            input_length: 128,
            output_length: 32,
            batch_size: 1,
            backend: "cpu".to_string(),
        };

        let result = bench.benchmark_decode(&config).unwrap();
        assert!(result.time_per_output_token_ms > 0.0);
    }

    #[allow(deprecated)]
    #[test]
    fn test_benchmark_end_to_end() {
        let bench = SingleModelBench::new();
        let config = BenchmarkConfig {
            warmup_iterations: 2,
            iterations: 5,
            input_length: 128,
            output_length: 32,
            batch_size: 1,
            backend: "cpu".to_string(),
        };

        let result = bench.benchmark_end_to_end(&config).unwrap();
        assert!(result.time_to_first_token_ms > 0.0);
        assert!(result.time_per_output_token_ms > 0.0);
        assert!(result.total_latency_ms > 0.0);
    }

    #[cfg(feature = "serving")]
    #[test]
    fn test_real_benchmark_runner_builder() {
        let runner = RealBenchmarkRunner::new("http://localhost:8080".to_string())
            .with_warmup(3)
            .with_measured_requests(50)
            .with_timeout(30);

        assert_eq!(runner.server_url(), "http://localhost:8080");
    }

    #[cfg(feature = "serving")]
    #[test]
    fn test_scenario_to_benchmark_result() {
        let scenario = ScenarioResult {
            scenario_name: "128_in_32_out".to_string(),
            input_tokens: 128,
            output_tokens: 32,
            concurrent_requests: 1,
            successful_requests: 100,
            failed_requests: 0,
            ttft: crate::output_schema::LatencyPercentiles {
                p50_ms: 50.0,
                p95_ms: 75.0,
                p99_ms: 100.0,
            },
            tpot: crate::output_schema::LatencyPercentiles {
                p50_ms: 15.0,
                p95_ms: 20.0,
                p99_ms: 25.0,
            },
            e2e_latency: crate::output_schema::LatencyPercentiles {
                p50_ms: 530.0,
                p95_ms: 675.0,
                p99_ms: 900.0,
            },
            requests_per_second: 1.8,
            input_tokens_per_second: 230.4,
            output_tokens_per_second: 57.6,
            error_rate: 0.0,
            gpu_memory_mb: 2048.0,
            prefix_cache_hit_ratio: Some(0.85),
        };

        let config = BenchmarkConfig {
            warmup_iterations: 5,
            iterations: 100,
            input_length: 128,
            output_length: 32,
            batch_size: 1,
            backend: "cuda".to_string(),
        };

        let result = RealBenchmarkRunner::scenario_to_benchmark_result(
            &scenario,
            &config,
            "real_e2e_128_32",
        );

        assert_eq!(result.name, "real_e2e_128_32");
        assert_eq!(result.time_to_first_token_ms, 50.0);
        assert_eq!(result.time_per_output_token_ms, 15.0);
        assert_eq!(result.total_latency_ms, 530.0);
        assert_eq!(result.throughput_tokens_per_sec, 57.6);
        assert_eq!(result.memory_usage_mb, 2048.0);
    }
}
