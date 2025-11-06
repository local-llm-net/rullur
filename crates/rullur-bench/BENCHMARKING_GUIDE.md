# Rullur Benchmarking Guide

## Overview

Rullur includes a comprehensive benchmarking infrastructure designed to:
- Measure performance against competitive frameworks (Modular MAX, vLLM)
- Identify bottlenecks and optimization opportunities
- Track performance regressions in CI
- Guide development priorities based on data

## Quick Start

### Running Benchmarks

```bash
# Run the comprehensive benchmark suite
cargo run --package rullur-bench --example full_benchmark

# Run specific benchmark types
cargo bench --package rullur-bench --bench single_model
cargo bench --package rullur-bench --bench multi_model
```

### Example Output

The benchmark suite provides detailed metrics including:
- **Time to First Token (TTFT)**: Latency for first token generation
- **Time per Output Token (TPOT)**: Average latency per subsequent token
- **Throughput**: Tokens generated per second
- **Memory Usage**: Peak and average memory consumption

## Architecture

### Benchmark Suite Components

```
rullur-bench/
├── src/
│   ├── metrics.rs          # Core metrics collection
│   ├── single_model.rs     # Single-model benchmarks
│   ├── multi_model.rs      # Multi-model benchmarks
│   ├── real_workload.rs    # Real operation benchmarks
│   ├── profiling.rs        # Bottleneck analysis
│   ├── comparison.rs       # Baseline comparisons
│   ├── reporting.rs        # Report generation
│   └── runner.rs           # Orchestration
├── benches/                # Criterion benchmarks
└── examples/
    └── full_benchmark.rs   # Complete example
```

### Benchmark Types

#### 1. Single-Model Benchmarks

Measures performance of individual models in isolation:
- **Prefill**: Prompt processing phase
- **Decode**: Token generation phase
- **End-to-End**: Complete inference pipeline

```rust
use rullur_bench::{BenchmarkConfig, single_model::SingleModelBench};

let bench = SingleModelBench::new();
let config = BenchmarkConfig {
    warmup_iterations: 5,
    iterations: 100,
    input_length: 128,
    output_length: 128,
    batch_size: 1,
    backend: "cpu".to_string(),
};

let result = bench.benchmark_end_to_end(&config)?;
println!("Throughput: {:.2} tok/s", result.throughput_tokens_per_sec);
```

#### 2. Multi-Model Benchmarks

Evaluates multi-model serving capabilities (Aegaeon-style):
- **Concurrent Models**: Serving 2, 4, 8+ models simultaneously
- **Switching Overhead**: Cost of model transitions
- **Memory Sharing**: Efficiency of component reuse

```rust
use rullur_bench::multi_model::MultiModelBench;

let bench = MultiModelBench::new();
let result = bench.benchmark_n_models(&config, 8)?;
println!("8 models: {:.2} MB memory", result.memory_usage_mb);
```

#### 3. Real Workload Benchmarks

Actual operation execution (not mocked):
- **GEMM**: Matrix multiplication
- **RMSNorm**: Root mean square normalization
- **Memory Pool**: Allocation/deallocation performance

```rust
use rullur_bench::real_workload::RealWorkloadBench;

let bench = RealWorkloadBench::new()?;
let results = bench.run_all(&config);
```

## Profiling and Analysis

### Bottleneck Identification

The profiling module tracks operation-level performance:

```rust
use rullur_bench::profiling::{Profiler, BottleneckAnalyzer};

let mut profiler = Profiler::new();

// Profile an operation
let scope = profiler.start("gemm");
// ... perform operation ...
if let Some((name, duration)) = scope.finish() {
    profiler.record(name, duration);
}

// Analyze results
profiler.print_summary();
```

### Memory Profiling

Track memory usage throughout execution:

```rust
use rullur_bench::profiling::MemoryProfiler;

let mut mem_profiler = MemoryProfiler::new();

// Record snapshots
mem_profiler.snapshot("weights", allocated, in_use);

// Analyze
mem_profiler.print_summary();
println!("Peak: {:.2} MB", mem_profiler.peak_usage_mb());
```

## Baseline Comparisons

### Comparing Against MAX and vLLM

```rust
use rullur_bench::comparison::BaselineRegistry;

let registry = BaselineRegistry::new();

// Get comparisons
let comparisons = registry.compare_to_all(&result);

// Print comparison report
rullur_bench::comparison::print_comparison_report(&comparisons);
```

### Adding Custom Baselines

```rust
use rullur_bench::comparison::{BaselineData, BaselineSystem};

registry.add_baseline(
    "custom_baseline".to_string(),
    BaselineData {
        system: BaselineSystem::Custom("MySystem".to_string()),
        config,
        result: my_result,
    },
);
```

## Report Generation

### Output Formats

Generate reports in multiple formats:

```rust
use rullur_bench::reporting::{export_all_formats, ReportFormat};
use std::path::Path;

// Export all formats (JSON, Markdown, CSV)
export_all_formats(&results, Path::new("./benchmark_results"))?;

// Or export specific format
rullur_bench::reporting::save_report(
    &results,
    ReportFormat::JSON,
    Path::new("results.json"),
)?;
```

### Example JSON Output

```json
[
  {
    "name": "gemm_128x128_batch1",
    "config": {
      "warmup_iterations": 5,
      "iterations": 100,
      "input_length": 128,
      "output_length": 128,
      "batch_size": 1,
      "backend": "cpu"
    },
    "time_to_first_token_ms": 0.04,
    "time_per_output_token_ms": 0.0,
    "total_latency_ms": 0.04,
    "throughput_tokens_per_sec": 26431.52,
    "memory_usage_mb": 0.0,
    "latency_std_dev_ms": 0.01
  }
]
```

## Comprehensive Runner

### Using BenchmarkRunner

The `BenchmarkRunner` orchestrates all benchmarks:

```rust
use rullur_bench::runner::{BenchmarkRunner, RunnerConfig};

// Configure
let config = RunnerConfig {
    benchmark_config: BenchmarkConfig {
        warmup_iterations: 5,
        iterations: 100,
        input_length: 128,
        output_length: 128,
        batch_size: 1,
        backend: "cpu".to_string(),
    },
    enable_profiling: true,
    enable_real_workloads: true,
    enable_comparisons: true,
    output_dir: Some("benchmark_results".to_string()),
    export_all: true,
};

// Run
let mut runner = BenchmarkRunner::new(config)?;
let report = runner.run_all()?;

// Analyze
report.print_aggregate_summary();
```

### Output Structure

```
benchmark_results/
├── results.json      # Machine-readable data
├── results.md        # Markdown table
└── results.csv       # Spreadsheet format
```

## Performance Targets

Based on the [integrated roadmap](../../ROADMAP_INTEGRATED.md):

### Phase 2 (Current) - Baseline Establishment
- **Target**: Know where we stand
- **Metrics**: Establish baseline vs MAX/vLLM
- **Expected**: 50-60% of MAX (unoptimized)

### Phase 3 - Optimization
- **Target**: 90-95% of MAX
- **Throughput**: 80-85 tokens/sec (vs MAX's 90)
- **TTFT**: 115-130ms (vs MAX's 111ms)
- **GPU Utilization**: 88-92%

### Phase 4 - Production Excellence
- **Target**: 95%+ of MAX
- **Multi-Model**: 7+ models per GPU
- **Switching Overhead**: <5%
- **Token-Level Scheduling**: Implemented

### Phase 5 - Market Leadership
- **Target**: 100-110% of MAX (specialized workloads)
- **Multi-Model**: Match Aegaeon (7+ models, 90% util, 3% overhead)

## Best Practices

### 1. Warmup Iterations

Always use warmup iterations to account for:
- JIT compilation
- Cache warming
- Memory pool initialization

```rust
let config = BenchmarkConfig {
    warmup_iterations: 5,  // Recommended minimum
    iterations: 100,       // For statistical significance
    // ...
};
```

### 2. Statistical Significance

Use enough iterations for reliable statistics:
- **Micro-benchmarks**: 100+ iterations
- **End-to-end**: 10-20 iterations
- **Long-running**: 5-10 iterations

### 3. Consistent Conditions

- Run on same hardware
- Close background applications
- Use consistent input sizes
- Document system configuration

### 4. Tracking Over Time

```bash
# Save baseline
cargo run --package rullur-bench --example full_benchmark > baseline.txt

# Compare after changes
cargo run --package rullur-bench --example full_benchmark > current.txt
diff baseline.txt current.txt
```

## CI Integration

### GitHub Actions Example

```yaml
name: Benchmarks

on: [push, pull_request]

jobs:
  benchmark:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v3

      - name: Run benchmarks
        run: cargo bench --package rullur-bench

      - name: Compare with baseline
        run: |
          cargo run --package rullur-bench --example full_benchmark \
            > current_results.txt
          # Compare and fail if regression > 5%
```

## Troubleshooting

### Issue: Benchmarks too fast/unrealistic

**Cause**: Using simulated benchmarks instead of real workloads

**Solution**: Ensure `enable_real_workloads = true` in `RunnerConfig`

### Issue: High variance in results

**Cause**: Insufficient warmup or background processes

**Solution**:
- Increase `warmup_iterations`
- Close background applications
- Run multiple times and use median

### Issue: Out of memory

**Cause**: Large batch sizes or many concurrent models

**Solution**:
- Reduce `batch_size`
- Reduce number of concurrent models in multi-model benchmarks
- Increase system memory

## Advanced Usage

### Custom Benchmarks

Create custom benchmarks by implementing your own:

```rust
pub struct MyCustomBench {
    // ...
}

impl MyCustomBench {
    pub fn benchmark_custom(&self, config: &BenchmarkConfig)
        -> Result<BenchmarkResult, RullurError> {
        let mut latencies = Vec::new();

        // Warmup
        for _ in 0..config.warmup_iterations {
            self.run_iteration()?;
        }

        // Measure
        for _ in 0..config.iterations {
            let start = Instant::now();
            self.run_iteration()?;
            latencies.push(start.elapsed().as_secs_f64() * 1000.0);
        }

        let stats = Statistics::new(latencies);

        Ok(BenchmarkResult {
            name: "my_custom_benchmark".to_string(),
            config: config.clone(),
            time_to_first_token_ms: stats.mean(),
            // ... other fields
        })
    }
}
```

### Integration Testing

Use benchmarks to verify optimizations:

```rust
#[test]
fn test_optimization_improved_performance() {
    let before = benchmark_operation_before();
    let after = benchmark_operation_after();

    // Verify improvement
    assert!(after.throughput_tokens_per_sec > before.throughput_tokens_per_sec);
}
```

## Resources

- [Modular MAX Benchmarks](https://docs.modular.com/max/benchmark)
- [vLLM Performance Guide](https://docs.vllm.ai)
- [Aegaeon Paper](https://arxiv.org/abs/2404.00279)
- [Criterion.rs Documentation](https://bheisler.github.io/criterion.rs/book/)

## Contributing

When adding new benchmarks:
1. Follow existing patterns in `src/`
2. Add tests in the same file
3. Update this documentation
4. Add comparison baselines if available
5. Include in `BenchmarkSuite::run_all()`

## License

Apache 2.0 - See LICENSE file
