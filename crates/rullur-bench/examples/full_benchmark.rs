//! Complete benchmark example
//!
//! This example demonstrates:
//! 1. Running single-model and multi-model benchmarks
//! 2. Running real workload benchmarks with actual operations
//! 3. Comparing against baselines (MAX, vLLM)
//! 4. Profiling and bottleneck analysis
//! 5. Generating reports in multiple formats
//!
//! Run with: cargo run --package rullur-bench --example full_benchmark

use rullur_bench::{
    runner::{BenchmarkRunner, RunnerConfig},
    BenchmarkConfig,
};

fn main() {
    // Configure benchmark parameters
    let bench_config = BenchmarkConfig {
        warmup_iterations: 5,
        iterations: 100,
        input_length: 128,
        output_length: 128,
        batch_size: 1,
        backend: "cpu".to_string(),
    };

    println!("Configuration:");
    println!("  Input Length: {}", bench_config.input_length);
    println!("  Output Length: {}", bench_config.output_length);
    println!("  Batch Size: {}", bench_config.batch_size);
    println!("  Backend: {}", bench_config.backend);
    println!("  Iterations: {}\n", bench_config.iterations);

    // Create runner configuration. Synthetic suite stays OFF — production-style
    // numbers come from RealBenchmarkRunner (serving feature) against a live server.
    let runner_config = RunnerConfig {
        benchmark_config: bench_config,
        enable_profiling: true,
        enable_real_workloads: true,
        enable_comparisons: true,
        output_dir: Some("benchmark_results".to_string()),
        export_all: true,
        enable_synthetic_simulated: false,
    };

    // Create and run benchmark runner
    let mut runner = BenchmarkRunner::new(runner_config).unwrap();
    let report = runner.run_all().unwrap();

    // Print aggregate summary
    report.print_aggregate_summary();

    // Print key findings
    println!("╔═══════════════════════════════════════════════════════════╗");
    println!("║         KEY FINDINGS                                       ║");
    println!("╚═══════════════════════════════════════════════════════════╝\n");

    if let Some(prefill) = report
        .results
        .iter()
        .find(|r| r.name.starts_with("prefill"))
    {
        println!("Prefill Performance:");
        println!(
            "  Throughput: {:.2} tokens/sec",
            prefill.throughput_tokens_per_sec
        );
        println!("  Latency: {:.2} ms", prefill.total_latency_ms);
    }

    if let Some(decode) = report.results.iter().find(|r| r.name.starts_with("decode")) {
        println!("\nDecode Performance:");
        println!(
            "  Time per token: {:.2} ms",
            decode.time_per_output_token_ms
        );
        println!(
            "  Throughput: {:.2} tokens/sec",
            decode.throughput_tokens_per_sec
        );
    }

    if let Some(multi) = report
        .results
        .iter()
        .find(|r| r.name.starts_with("multi_model"))
    {
        println!("\nMulti-Model Performance:");
        println!(
            "  Aggregate throughput: {:.2} tokens/sec",
            multi.throughput_tokens_per_sec
        );
        println!("  Memory usage: {:.2} MB", multi.memory_usage_mb);
    }

    // Real workload performance
    if let Some(gemm) = report.results.iter().find(|r| r.name.starts_with("gemm")) {
        println!("\nGEMM Performance (Real Workload):");
        println!("  Latency: {:.2} ms", gemm.total_latency_ms);
        println!(
            "  Throughput: {:.2} ops/sec",
            gemm.throughput_tokens_per_sec
        );
    }

    // Calculate performance vs targets
    println!("\n╔═══════════════════════════════════════════════════════════╗");
    println!("║         PROGRESS TOWARDS TARGETS                          ║");
    println!("╚═══════════════════════════════════════════════════════════╝\n");

    if !report.comparisons.is_empty() {
        let max_comparison = report
            .comparisons
            .iter()
            .find(|c| c.baseline_name.contains("max"))
            .or_else(|| report.comparisons.first());

        if let Some(comp) = max_comparison {
            let avg_perf = (comp.tpot_speedup + comp.throughput_improvement) / 2.0;
            let pct_of_max = avg_perf * 100.0;

            println!("Current Performance: {:.1}% of MAX", pct_of_max);
            println!("Target: 95-110% of MAX\n");

            if pct_of_max >= 95.0 && pct_of_max <= 110.0 {
                println!("✅ ON TRACK: Within target range!");
            } else if pct_of_max > 110.0 {
                println!("🚀 EXCEEDING: Above target!");
            } else {
                let gap = 95.0 - pct_of_max;
                println!("📊 GAP: {:.1}% improvement needed to reach target", gap);
                println!("\nRecommended optimizations:");
                println!("  1. Optimize CUDA kernels (expected +40-60% speedup)");
                println!("  2. Implement advanced fusion patterns (expected +30-40% speedup)");
                println!("  3. Optimize memory layout and access patterns");
                println!("  4. Add quantization support (INT8/INT4)");
            }
        }
    } else {
        println!("No baseline comparisons available.");
        println!("This is likely because the benchmark configuration doesn't match");
        println!("any predefined baselines. Run with matching parameters to compare.");
    }

    println!("\n╔═══════════════════════════════════════════════════════════╗");
    println!("║         BENCHMARK COMPLETE                                 ║");
    println!("╚═══════════════════════════════════════════════════════════╝\n");
}
