# Rullur Benchmark Suite

Comprehensive benchmarking infrastructure for measuring and comparing Rullur's performance.

## Overview

This crate provides tools to:
- Measure single-model and multi-model performance
- Compare against baselines (Modular MAX, vLLM)
- Track progress towards performance targets (95-110% of MAX)
- Identify optimization opportunities
- Generate reports in multiple formats (Console, JSON, Markdown, CSV)

## Quick Start

### Run All Benchmarks

```bash
# Run the comprehensive benchmark suite
cargo run --package rullur-bench --example full_benchmark

# Run specific benchmark categories
cargo bench --package rullur-bench --bench single_model
cargo bench --package rullur-bench --bench multi_model
cargo bench --package rullur-bench --bench fusion_benchmarks
```

### Run Specific Fusion Benchmarks

```bash
# Run all fusion benchmarks
cargo bench --package rullur-bench --bench fusion_benchmarks

# Run only RmsNorm+GEMM fusion benchmarks
cargo bench --package rullur-bench --bench fusion_benchmarks "rmsnorm_gemm_fusion"

# Run only memory overhead benchmarks
cargo bench --package rullur-bench --bench fusion_benchmarks "memory_overhead"
```

## Benchmark Categories

### 1. Single-Model Benchmarks

Measures performance of individual models:
- **Prefill**: Prompt processing latency and throughput
- **Decode**: Token generation speed (time per output token)
- **End-to-End**: Complete inference pipeline (TTFT + TPOT)

```rust
use rullur_bench::{BenchmarkConfig, BenchmarkSuite};

let suite = BenchmarkSuite::new();
let config = BenchmarkConfig::default();

let results = suite.single_model.run_all(&config);
```

### 2. Multi-Model Benchmarks

Tests multi-model serving capabilities (Aegaeon-style):
- Concurrent model serving (2, 4, 8 models)
- Model switching overhead (target: <5%)
- Memory sharing efficiency (target: >50% savings)

```rust
let results = suite.multi_model.run_all(&config);
```

### 3. Fusion Benchmarks

Measures performance gains from kernel fusion:
- **RmsNorm+GEMM**: Expected 1.7x speedup
- **Attention patterns**: Flash attention optimizations
- **Elementwise chains**: Fused operations
- **Memory overhead**: Compute vs memory bound analysis

## Comparison Framework

### Compare Against Baselines

```rust
use rullur_bench::comparison::{BaselineRegistry, print_comparison_report};

let registry = BaselineRegistry::new();
let comparisons = registry.compare_to_all(&your_result);
print_comparison_report(&comparisons);
```

### Available Baselines

The registry includes published performance data from:
- **Modular MAX**: 16-48% faster than vLLM
- **vLLM**: Common baseline for LLM inference

### Add Custom Baselines

```rust
use rullur_bench::comparison::{BaselineSystem, BaselineData};

let custom_baseline = BaselineData {
    system: BaselineSystem::Custom("MySystem".to_string()),
    config: your_config,
    result: your_result,
};

registry.add_baseline("my_baseline".to_string(), custom_baseline);
```

## Reporting

### Generate Reports

```rust
use rullur_bench::reporting::{ReportFormat, export_all_formats};
use std::path::Path;

// Export to multiple formats
export_all_formats(&results, Path::new("benchmark_results"))?;

// This generates:
// - results.json (machine-readable)
// - results.md (documentation)
// - results.csv (data analysis)
```

### Report Formats

- **Console**: Human-readable terminal output
- **JSON**: Machine-readable for CI/CD integration
- **Markdown**: Documentation and GitHub-friendly
- **CSV**: Data analysis with spreadsheets

## Performance Targets

Based on the integrated roadmap (ROADMAP_INTEGRATED.md):

| Phase | Timeline | Target Performance |
|-------|----------|-------------------|
| Phase 2 | Jan-Apr 2025 | 70-80% of MAX |
| Phase 3 | Apr-Jul 2025 | 90-95% of MAX |
| Phase 4 | Jul-Oct 2025 | 95%+ of MAX |
| Phase 5 | Oct-Jan 2026 | 100-110% of MAX |

### North Star Metrics

- **Single-model**: 95-110% of MAX performance
- **Multi-model**: 7+ models per GPU with 90%+ utilization
- **Switching overhead**: 3-5% (matching Aegaeon)

## Key Metrics

### Time to First Token (TTFT)
Latency from request to first token output. Lower is better.

### Time Per Output Token (TPOT)
Average generation speed per token. Lower is better.

### Throughput
Tokens generated per second. Higher is better.

### Memory Usage
Peak memory consumption. Lower is better (especially for multi-model).

## CI Integration

Add to your CI pipeline:

```yaml
# .github/workflows/benchmarks.yml
- name: Run benchmarks
  run: |
    cargo bench --package rullur-bench -- --output-format json > results.json

- name: Compare against baseline
  run: |
    cargo run --package rullur-bench --example full_benchmark
```

## Interpreting Results

### Speedup Ratios
- `> 1.05`: Candidate is faster/better (>5% improvement)
- `0.95 - 1.05`: Similar performance (within 5%)
- `< 0.95`: Candidate is slower/worse (>5% regression)

### Example Output

```
╔═══════════════════════════════════════════════════════════╗
║         PERFORMANCE COMPARISON REPORT                    ║
╚═══════════════════════════════════════════════════════════╝

Baseline:  max_llama3_8b_128_128
Candidate: rullur_llama3_8b_128_128

  Time to First Token: 1.20x (20.0% faster)
  Time per Output Token: 1.15x (15.0% faster)
  Throughput: 1.18x (18.0% higher)
  Memory Usage: 0.95x (5.0% less)

✅ Overall: 17.7% better than baseline
🎯 WITHIN TARGET RANGE (95-110% of MAX)
```

## Optimization Priorities

The benchmarks help identify optimization opportunities:

1. **If TTFT is slow**: Optimize prefill phase
   - Improve GEMM performance
   - Reduce memory allocations
   - Optimize prompt batching

2. **If TPOT is slow**: Optimize decode phase
   - Implement kernel fusion
   - Optimize KV cache access
   - Use FlashAttention

3. **If memory is high**: Reduce memory footprint
   - Implement memory pools
   - Share components across models
   - Use quantization

4. **If multi-model is slow**: Improve scheduling
   - Reduce switching overhead
   - Implement token-level scheduling
   - Optimize memory sharing

## Examples

See `examples/full_benchmark.rs` for a complete example showing:
- Running all benchmark types
- Comparing against baselines
- Generating reports
- Tracking progress towards targets

## Future Work

Planned additions:
- [ ] Real model execution (currently using mocks)
- [ ] CUDA backend benchmarks
- [ ] Multi-GPU benchmarks
- [ ] Quantization benchmarks (INT8, INT4)
- [ ] Long-context benchmarks (32K+ tokens)
- [ ] Continuous benchmarking dashboard
- [ ] Automated regression detection

## Contributing

When adding new benchmarks:
1. Follow the existing structure in `single_model.rs` or `multi_model.rs`
2. Add corresponding criterion benchmarks in `benches/`
3. Update this README
4. Add tests for new functionality

## License

Apache-2.0
