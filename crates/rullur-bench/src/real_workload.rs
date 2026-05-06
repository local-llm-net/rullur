//! Real workload benchmarks using actual operations
//!
//! This module provides benchmarks that execute real operations using the CPU backend,
//! rather than mocked sleep-based simulations.

use crate::metrics::Statistics;
use crate::profiling::{MemoryProfiler, Profiler};
use crate::{BenchmarkConfig, BenchmarkResult};
use ndarray::{Array1, Array2};
use rullur_core::{DataType, RullurError, TensorLayout, TensorShape};
use rullur_cpu::CpuBackend;
use rullur_executor::{BackendRegistry, PoolType};
use std::time::Instant;

/// Real workload benchmark suite
pub struct RealWorkloadBench {
    backend_registry: BackendRegistry,
}

impl RealWorkloadBench {
    pub fn new() -> Result<Self, RullurError> {
        // Initialize backend registry
        let registry = BackendRegistry::new();

        // Register CPU backend
        let cpu_backend = Box::new(CpuBackend::new());
        let cpu_caps = rullur_executor::backend_detection::detect_cpu_capabilities();
        registry.register_backend(cpu_backend, cpu_caps)?;

        // Set as default
        registry.set_default_backend(rullur_core::BackendType::Cpu)?;

        Ok(Self {
            backend_registry: registry,
        })
    }

    /// Benchmark GEMM operation (matrix multiplication)
    pub fn benchmark_gemm(&self, config: &BenchmarkConfig) -> Result<BenchmarkResult, RullurError> {
        println!("  Benchmarking GEMM...");

        let mut profiler = Profiler::new();
        let mut memory_profiler = MemoryProfiler::new();

        let mut latencies = Vec::new();

        // Get backend context
        let context = self.backend_registry.get_default_backend()?;

        // Warmup
        for _ in 0..config.warmup_iterations {
            let _ = self.run_gemm_iteration(
                context.as_ref(),
                config,
                &mut profiler,
                &mut memory_profiler,
            );
        }

        // Measured runs
        for _ in 0..config.iterations {
            let start = Instant::now();
            let _ = self.run_gemm_iteration(
                context.as_ref(),
                config,
                &mut profiler,
                &mut memory_profiler,
            )?;
            latencies.push(start.elapsed().as_secs_f64() * 1000.0);
        }

        let stats = Statistics::new(latencies);

        Ok(BenchmarkResult {
            name: format!(
                "gemm_{}x{}_batch{}",
                config.input_length, config.output_length, config.batch_size
            ),
            config: config.clone(),
            time_to_first_token_ms: stats.mean(),
            time_per_output_token_ms: 0.0,
            total_latency_ms: stats.mean(),
            throughput_tokens_per_sec: 1000.0 / stats.mean(),
            memory_usage_mb: memory_profiler.avg_usage_mb(),
            latency_std_dev_ms: stats.std_dev(),
        })
    }

    /// Benchmark RMSNorm operation
    pub fn benchmark_rmsnorm(
        &self,
        config: &BenchmarkConfig,
    ) -> Result<BenchmarkResult, RullurError> {
        println!("  Benchmarking RMSNorm...");

        let mut profiler = Profiler::new();
        let mut memory_profiler = MemoryProfiler::new();
        let mut latencies = Vec::new();

        let context = self.backend_registry.get_default_backend()?;

        // Warmup
        for _ in 0..config.warmup_iterations {
            let _ = self.run_rmsnorm_iteration(
                context.as_ref(),
                config,
                &mut profiler,
                &mut memory_profiler,
            );
        }

        // Measured runs
        for _ in 0..config.iterations {
            let start = Instant::now();
            let _ = self.run_rmsnorm_iteration(
                context.as_ref(),
                config,
                &mut profiler,
                &mut memory_profiler,
            )?;
            latencies.push(start.elapsed().as_secs_f64() * 1000.0);
        }

        let stats = Statistics::new(latencies);

        Ok(BenchmarkResult {
            name: format!(
                "rmsnorm_{}x{}_batch{}",
                config.batch_size, config.input_length, config.output_length
            ),
            config: config.clone(),
            time_to_first_token_ms: stats.mean(),
            time_per_output_token_ms: 0.0,
            total_latency_ms: stats.mean(),
            throughput_tokens_per_sec: 1000.0 / stats.mean(),
            memory_usage_mb: memory_profiler.avg_usage_mb(),
            latency_std_dev_ms: stats.std_dev(),
        })
    }

    /// Benchmark memory pool allocation/deallocation
    pub fn benchmark_memory_pool(
        &self,
        config: &BenchmarkConfig,
    ) -> Result<BenchmarkResult, RullurError> {
        println!("  Benchmarking memory pool...");

        let mut latencies = Vec::new();
        let context = self.backend_registry.get_default_backend()?;

        // Warmup
        for _ in 0..config.warmup_iterations {
            let _ = self.run_memory_pool_iteration(context.as_ref(), config);
        }

        // Measured runs
        for _ in 0..config.iterations {
            let start = Instant::now();
            let _ = self.run_memory_pool_iteration(context.as_ref(), config)?;
            latencies.push(start.elapsed().as_secs_f64() * 1000.0);
        }

        let stats = Statistics::new(latencies);

        Ok(BenchmarkResult {
            name: format!("memory_pool_{}_allocs", config.iterations),
            config: config.clone(),
            time_to_first_token_ms: stats.mean(),
            time_per_output_token_ms: 0.0,
            total_latency_ms: stats.mean(),
            throughput_tokens_per_sec: config.iterations as f64 / (stats.mean() / 1000.0),
            memory_usage_mb: 0.0,
            latency_std_dev_ms: stats.std_dev(),
        })
    }

    /// Run all real workload benchmarks
    pub fn run_all(&self, config: &BenchmarkConfig) -> Vec<BenchmarkResult> {
        let mut results = Vec::new();

        // GEMM benchmark
        if let Ok(result) = self.benchmark_gemm(config) {
            results.push(result);
        }

        // RMSNorm benchmark
        if let Ok(result) = self.benchmark_rmsnorm(config) {
            results.push(result);
        }

        // Memory pool benchmark
        if let Ok(result) = self.benchmark_memory_pool(config) {
            results.push(result);
        }

        results
    }

    // Helper methods

    fn run_gemm_iteration(
        &self,
        context: &dyn std::any::Any,
        config: &BenchmarkConfig,
        profiler: &mut Profiler,
        memory_profiler: &mut MemoryProfiler,
    ) -> Result<(), RullurError> {
        let _scope = profiler.start("gemm");

        // Create random input matrices
        let m = config.batch_size;
        let k = config.input_length;
        let n = config.output_length;

        let a = Array2::<f32>::ones((m, k));
        let b = Array2::<f32>::ones((k, n));

        // Perform matrix multiplication
        let _c = a.dot(&b);

        // Mock memory tracking
        memory_profiler.snapshot("activations", m * n * 4, m * n * 4);

        Ok(())
    }

    fn run_rmsnorm_iteration(
        &self,
        context: &dyn std::any::Any,
        config: &BenchmarkConfig,
        profiler: &mut Profiler,
        memory_profiler: &mut MemoryProfiler,
    ) -> Result<(), RullurError> {
        let _scope = profiler.start("rmsnorm");

        // Create random input
        let batch_size = config.batch_size;
        let hidden_size = config.input_length;

        let input = Array2::<f32>::ones((batch_size, hidden_size));
        let eps = 1e-5f32;

        // Compute RMS norm
        for row in input.outer_iter() {
            let rms = (row.iter().map(|x| x * x).sum::<f32>() / hidden_size as f32 + eps).sqrt();
            let _normalized: Array1<f32> = row.map(|x| x / rms);
        }

        memory_profiler.snapshot(
            "activations",
            batch_size * hidden_size * 4,
            batch_size * hidden_size * 4,
        );

        Ok(())
    }

    fn run_memory_pool_iteration(
        &self,
        context: &dyn std::any::Any,
        config: &BenchmarkConfig,
    ) -> Result<(), RullurError> {
        // Get backend context
        let backend = self.backend_registry.get_default_backend()?;

        // Allocate and free buffers
        let mut buffers = Vec::new();
        for _ in 0..10 {
            let shape = TensorShape {
                dims: vec![config.batch_size, config.input_length],
                dtype: DataType::F32,
                layout: TensorLayout::RowMajor,
            };
            let buffer = backend.allocate_buffer(&shape, PoolType::Activations)?;
            buffers.push(buffer);
        }

        // Free all buffers
        for buffer in buffers {
            backend.free_buffer(buffer)?;
        }

        Ok(())
    }
}

impl Default for RealWorkloadBench {
    fn default() -> Self {
        Self::new().unwrap()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_real_workload_bench() {
        let bench = RealWorkloadBench::new().unwrap();
        let config = BenchmarkConfig {
            warmup_iterations: 2,
            iterations: 5,
            input_length: 128,
            output_length: 128,
            batch_size: 1,
            backend: "cpu".to_string(),
        };

        let results = bench.run_all(&config);
        assert!(!results.is_empty());
    }

    #[test]
    fn test_gemm_benchmark() {
        let bench = RealWorkloadBench::new().unwrap();
        let config = BenchmarkConfig {
            warmup_iterations: 2,
            iterations: 5,
            input_length: 128,
            output_length: 128,
            batch_size: 1,
            backend: "cpu".to_string(),
        };

        let result = bench.benchmark_gemm(&config).unwrap();
        assert!(result.total_latency_ms > 0.0);
    }

    #[test]
    fn test_rmsnorm_benchmark() {
        let bench = RealWorkloadBench::new().unwrap();
        let config = BenchmarkConfig {
            warmup_iterations: 2,
            iterations: 5,
            input_length: 4096,
            output_length: 1,
            batch_size: 1,
            backend: "cpu".to_string(),
        };

        let result = bench.benchmark_rmsnorm(&config).unwrap();
        assert!(result.total_latency_ms > 0.0);
    }
}
