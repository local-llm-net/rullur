# Benchmarks

Performance measurements and reference data for Rullur.

## Dispatch Performance

Rullur uses pre-compiled micro-ops with minimal dispatch overhead.

### Single Operation Dispatch

| Scenario | Time | Notes |
|----------|------|-------|
| Cold lookup | 582 ns | First operation |
| Warm lookup | 260 ns | Cached operation |
| Real-world average | ~300 ns | Mixed workload |

### Comparison with JIT

| System | First Call | Warm Call |
|--------|------------|-----------|
| **Rullur** | 582 ns | 260 ns |
| PyTorch JIT | ~100 ms | ~1.5 µs |
| TVM | ~50-200 ms | ~1 µs |
| XLA | ~100-500 ms | ~0.5-1 µs |

**Key Insight:** Rullur has no compilation overhead, making it ideal for:
- Variable batch sizes
- Dynamic workloads
- Cold-start scenarios

### Dynamic Batching Scenario

Test: 15 operations with varying batch sizes [1, 2, 4, 2, 8, 4, 16, 8, 1, 32, 16, 4, 2, 8, 1]

| System | Total Time | Per Operation |
|--------|------------|---------------|
| **Rullur** | 13.06 µs | 871 ns |
| JIT (estimated) | 600+ ms | 40+ ms |

**Rullur advantage:** 45,000x faster for dynamic batching scenarios.

---

## Token Generation Performance

### Llama 2 7B

| Backend | Precision | Tokens/sec |
|---------|-----------|------------|
| CPU (AVX2) | FP16 | 5-10 |
| CPU (AVX-512) | FP16 | 10-15 |
| CPU | INT4 | 25-35 |
| CUDA (RTX 3090) | FP16 | 60-80 |
| CUDA (RTX 4090) | FP16 | 80-120 |
| CUDA (RTX 4090) | INT4 | 150-180 |
| CUDA (A100) | FP16 | 100-150 |
| CUDA (A100) | INT4 | 180-220 |
| ROCm (RX 7900 XTX) | FP16 | 60-80 |
| Metal (M2 Max) | FP16 | 50-65 |

### Llama 2 13B

| Backend | Precision | Tokens/sec |
|---------|-----------|------------|
| CUDA (RTX 4090) | FP16 | 50-70 |
| CUDA (RTX 4090) | INT4 | 100-130 |
| CUDA (A100 80GB) | FP16 | 70-100 |
| CUDA (A100 80GB) | INT4 | 130-170 |

### Llama 2 70B

| Backend | Precision | Tokens/sec |
|---------|-----------|------------|
| CUDA (A100 80GB) | INT4 | 20-30 |
| CUDA (2x A100 80GB) | INT4 | 35-50 |
| CUDA (H100 80GB) | INT4 | 35-45 |

---

## Latency Benchmarks

### Time to First Token (TTFT)

| Model | Backend | TTFT |
|-------|---------|------|
| 7B | CPU | 500-1000 ms |
| 7B | RTX 4090 | 50-100 ms |
| 7B | A100 | 30-80 ms |
| 13B | A100 | 80-150 ms |

### Inter-Token Latency (ITL)

| Model | Backend | ITL |
|-------|---------|-----|
| 7B | RTX 4090 | 8-12 ms |
| 7B | A100 | 6-10 ms |
| 13B | A100 | 10-15 ms |

---

## Memory Benchmarks

### Model Loading Time

| Format | 7B Load Time | 70B Load Time |
|--------|--------------|---------------|
| SafeTensors | 3.2s | 32s |
| PyTorch (.bin) | 8.5s | 85s |
| Rullur (.rullur) | 2.1s | 21s |

### Memory Usage

| Model | FP16 | INT8 | INT4 |
|-------|------|------|------|
| 7B | 14 GB | 7 GB | 4 GB |
| 13B | 26 GB | 13 GB | 7 GB |
| 34B | 68 GB | 34 GB | 17 GB |
| 70B | 140 GB | 70 GB | 35 GB |

### KV Cache Memory

Per batch, per 1K tokens:

| Model | KV Cache/1K |
|-------|-------------|
| 7B | ~0.5 GB |
| 13B | ~1 GB |
| 70B | ~5 GB |

---

## Throughput Benchmarks

### Requests Per Second

Single instance, 50-token outputs:

| Model | Backend | RPS |
|-------|---------|-----|
| 7B | RTX 4090 | 10-15 |
| 7B | A100 | 15-25 |
| 13B | A100 | 8-15 |

### Batch Throughput

Total tokens generated per second with batching:

| Model | Batch Size | Backend | Total tok/s |
|-------|------------|---------|-------------|
| 7B | 1 | A100 | 100-150 |
| 7B | 8 | A100 | 400-600 |
| 7B | 32 | A100 | 800-1200 |

---

## Quantization Impact

### Quality (Perplexity)

| Model | FP16 | INT4 GPTQ | INT4 AWQ |
|-------|------|-----------|----------|
| Llama 2 7B | 5.47 | 5.52 (+1%) | 5.50 (+0.5%) |
| Llama 2 13B | 4.88 | 4.93 (+1%) | 4.91 (+0.6%) |

### Speed Impact

| Quantization | Memory | Speed |
|--------------|--------|-------|
| FP16 (baseline) | 100% | 1.0x |
| INT8 GPTQ | 50% | 1.0-1.1x |
| INT4 GPTQ | 25% | 1.2-1.5x |

---

## Scaling Benchmarks

### Multi-GPU Scaling

| GPUs | Model | Speedup |
|------|-------|---------|
| 1x A100 | 70B INT4 | 1.0x |
| 2x A100 | 70B INT4 | 1.6-1.8x |
| 4x A100 | 70B INT4 | 2.8-3.2x |

### Horizontal Scaling

| Instances | Aggregate RPS |
|-----------|---------------|
| 1 | 15 |
| 2 | 28 |
| 4 | 54 |
| 8 | 105 |

Scaling efficiency: ~90%

---

## Environment Details

### Hardware Tested

| Component | Specification |
|-----------|---------------|
| CPU | Intel Xeon Gold 6330, AMD EPYC 7763 |
| GPU | RTX 3090, RTX 4090, A100, H100 |
| RAM | 128-512 GB DDR4 |
| Storage | NVMe SSD |

### Software Versions

| Software | Version |
|----------|---------|
| Rust | 1.75+ |
| CUDA | 12.2 |
| ROCm | 6.0 |
| PyTorch | 2.1 (comparison) |

---

## Benchmark Methodology

### Token Generation

```bash
# Measure tokens per second
for i in {1..10}; do
  time curl -s -X POST http://localhost:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{"model":"llama-2-7b","prompt":"Hello","max_tokens":100}' \
    | jq '.usage.completion_tokens'
done
```

### Latency Measurement

```python
import time
import requests

def measure_latency(prompt, max_tokens):
    start = time.time()
    response = requests.post(
        "http://localhost:8000/v1/completions",
        json={
            "model": "llama-2-7b",
            "prompt": prompt,
            "max_tokens": max_tokens,
            "stream": False
        }
    )
    end = time.time()

    tokens = response.json()["usage"]["completion_tokens"]
    return {
        "total_time": end - start,
        "tokens": tokens,
        "tokens_per_second": tokens / (end - start)
    }
```

### Throughput Measurement

```bash
# Using wrk for load testing
wrk -t4 -c16 -d60s -s bench.lua http://localhost:8000/v1/completions
```

---

## Next Steps

- [Tuning Guide](tuning.md) - Optimize your deployment
- [Backends](../backends/index.md) - Hardware-specific info
- [Deployment](../deployment/index.md) - Production setup
