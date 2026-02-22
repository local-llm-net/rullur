# Performance

This section covers performance tuning, benchmarks, and optimization techniques.

## Overview

Rullur is designed for high-performance LLM inference:

- **Low Overhead** - Pre-compiled micro-ops, ~260ns dispatch
- **Efficient Memory** - PagedAttention, KV cache optimization
- **Multi-Backend** - Optimized for each hardware target
- **Scalable** - From laptops to data centers

## Guides

| Guide | Description |
|-------|-------------|
| [Tuning Guide](tuning.md) | Performance optimization tips |
| [Benchmarks](benchmarks.md) | Performance measurements |

## Performance Highlights

### Dispatch Overhead

| Scenario | Time | Notes |
|----------|------|-------|
| Cold lookup | 582 ns | First operation |
| Warm lookup | 260 ns | Cached operation |
| Per-token overhead | < 0.1% | Vs. model compute |

### Token Generation

| Configuration | Tokens/sec |
|---------------|------------|
| 7B, CPU (AVX2) | 5-15 |
| 7B, CUDA (RTX 4090) | 80-120 |
| 7B, CUDA (A100) | 100-150 |
| 7B INT4, CUDA | 150-200 |

## Quick Optimization Checklist

### Hardware

- [ ] Use GPU backend if available
- [ ] Use fastest available GPU
- [ ] Ensure adequate VRAM
- [ ] Check for thermal throttling

### Configuration

- [ ] Set appropriate `max_batch_size`
- [ ] Use quantization for large models
- [ ] Match `max_seq_len` to workload
- [ ] Use release build (`--release`)

### Model

- [ ] Use SafeTensors format
- [ ] Consider GPTQ/AWQ quantization
- [ ] Match model size to hardware

## Performance Factors

### Model Size vs. Hardware

| Model | GPU VRAM (FP16) | GPU VRAM (INT4) |
|-------|-----------------|-----------------|
| 7B | 14 GB | 4 GB |
| 13B | 26 GB | 7 GB |
| 34B | 68 GB | 17 GB |
| 70B | 140 GB | 35 GB |

### Batch Size Impact

| Batch Size | Throughput | Latency |
|------------|------------|---------|
| 1 | Low | Low |
| 8 | Medium | Medium |
| 32 | High | High |

### Sequence Length Impact

| Max Seq | Memory | Use Case |
|---------|--------|----------|
| 512 | Minimal | Simple queries |
| 2048 | Moderate | General use |
| 8192 | High | Long documents |

## Architecture

### Pre-compiled Dispatch

Rullur uses pre-compiled operations instead of JIT:

```
Traditional JIT:
  New shape → Compile → Cache → Execute
  Overhead: 100+ ms first call

Rullur Dispatch:
  Any shape → Lookup → Execute
  Overhead: ~260 ns always
```

**Benefit:** No cold-start compilation, consistent latency

### Memory Efficiency

PagedAttention for KV cache:

```
Traditional:
  Allocate max_seq_len × batch_size × layers
  Often 50%+ wasted memory

PagedAttention:
  Allocate on-demand in pages
  < 5% memory waste
```

## Monitoring Performance

### Metrics Endpoint

```bash
curl http://localhost:8000/metrics
```

Key metrics:
- `avg_tokens_per_second` - Generation throughput
- `avg_generation_time` - Latency
- `gpu_cache_usage` - Memory utilization
- `num_requests_waiting` - Queue depth

### Profiling

```bash
# Start with debug logging
RULLUR_LOG_LEVEL=debug cargo run --release --bin rullur-server -- --config config.toml
```

## Next Steps

- [Tuning Guide](tuning.md) - Detailed optimization
- [Benchmarks](benchmarks.md) - Performance data
- [Backends](../backends/index.md) - Hardware-specific optimization
