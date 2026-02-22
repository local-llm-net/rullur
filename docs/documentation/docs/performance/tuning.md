# Performance Tuning

Optimize Rullur for your specific workload and hardware.

## Configuration Tuning

### Batch Size

**Impact:** Higher throughput vs. higher latency

```toml
[runtime]
max_batch_size = 8   # Default, balanced
```

| Batch Size | Best For |
|------------|----------|
| 1-4 | Low latency, interactive |
| 8-16 | Balanced |
| 32-64 | High throughput, batch processing |

**Finding optimal batch size:**

```bash
# Test different batch sizes
for bs in 1 4 8 16 32; do
  echo "Testing batch_size=$bs"
  # Run benchmark with batch size
done
```

### Sequence Length

**Impact:** Memory usage, context window

```toml
[runtime]
max_seq_len = 2048   # Default
```

| Max Seq | Memory Impact | Use Case |
|---------|---------------|----------|
| 512 | Low | Short queries |
| 2048 | Medium | General use |
| 4096 | High | Long documents |
| 8192+ | Very high | RAG, long context |

**Rule:** Set to maximum expected input + output length

### Thread Count (CPU)

```toml
[runtime]
backend = "cpu"
num_threads = 8
```

**Optimal threads = physical cores** (not hyperthreads)

```bash
# Linux
nproc --all

# macOS
sysctl -n hw.physicalcpu
```

---

## Model Optimization

### Quantization

Reduce memory, often improve speed:

```toml
[quantization]
type = "gptq"
bits = 4
group_size = 128
```

| Quantization | Memory | Speed | Quality |
|--------------|--------|-------|---------|
| None (FP16) | 100% | 1x | Best |
| GPTQ 8-bit | 50% | ~1x | Very good |
| GPTQ 4-bit | 25% | 1.2-1.5x | Good |

### Model Format

Use SafeTensors for fastest loading:

```toml
[weights]
format = "safetensors"  # Fastest
# format = "pytorch"    # Slower
```

---

## Backend-Specific Tuning

### CUDA

```toml
[runtime]
backend = "cuda"
max_batch_size = 16      # GPU handles larger batches
gpu_memory_fraction = 0.9 # Use 90% of VRAM
```

**GPU-specific settings:**

| GPU | Batch Size | Notes |
|-----|------------|-------|
| RTX 3060 | 4-8 | 12GB VRAM limit |
| RTX 4090 | 16-32 | 24GB VRAM |
| A100 40GB | 32-64 | High throughput |
| A100 80GB | 64-128 | Maximum throughput |

### ROCm

```toml
[runtime]
backend = "rocm"
max_batch_size = 16
```

**AMD-specific:**
- Use latest ROCm version
- Enable high performance mode: `rocm-smi --setperformancelevel high`

### Metal

```toml
[runtime]
backend = "metal"
max_batch_size = 8
```

**Apple Silicon-specific:**
- Close other GPU-intensive apps
- Ensure adequate cooling
- Higher memory configs allow larger batches

### CPU

```toml
[runtime]
backend = "cpu"
num_threads = 8
max_batch_size = 4    # CPU works better with smaller batches
```

**CPU-specific:**
- Build with native optimizations: `RUSTFLAGS="-C target-cpu=native"`
- Use quantization (INT4) for significant speedup

---

## Memory Optimization

### Reduce KV Cache Memory

```toml
[runtime]
max_seq_len = 2048    # Only what you need
max_batch_size = 8    # Balance with throughput
```

### Use Quantization

```toml
[quantization]
type = "gptq"
bits = 4              # 75% memory reduction
```

### Memory Estimation

```
Total Memory ≈ Model Weights + KV Cache + Overhead

Model Weights:
  FP16: 2 bytes × parameters
  INT4: 0.5 bytes × parameters

KV Cache:
  2 × layers × hidden_dim × max_seq_len × batch_size × 2 bytes

Example (7B, batch=8, seq=2048):
  Weights: 14 GB (FP16) or 4 GB (INT4)
  KV Cache: ~4 GB
  Total: 18 GB or 8 GB
```

---

## Latency Optimization

### Time to First Token (TTFT)

Minimize TTFT for interactive applications:

1. **Use streaming:**
   ```json
   {"stream": true}
   ```

2. **Pre-load model:**
   Model loading happens once at startup

3. **Smaller batch size:**
   ```toml
   max_batch_size = 4  # Lower latency
   ```

### Inter-token Latency

Optimize token generation speed:

1. **Use GPU backend**
2. **Enable quantization**
3. **Reduce sequence length overhead**

---

## Throughput Optimization

### Maximize Tokens/Second

1. **Increase batch size:**
   ```toml
   max_batch_size = 32
   ```

2. **Use quantization:**
   Smaller model = faster processing

3. **Scale horizontally:**
   Multiple instances behind load balancer

### Concurrent Requests

```toml
[runtime]
max_batch_size = 32   # Handle multiple requests per batch
```

---

## Profiling

### Built-in Metrics

```bash
curl http://localhost:8000/metrics
```

Key metrics to monitor:
- `avg_tokens_per_second` - Main throughput metric
- `avg_generation_time` - End-to-end latency
- `gpu_cache_usage` - Memory pressure indicator

### Debug Logging

```bash
RULLUR_LOG_LEVEL=debug cargo run --release --bin rullur-server
```

### GPU Profiling

**NVIDIA:**
```bash
nvidia-smi dmon -s um  # Memory and utilization
nsys profile --stats=true ./rullur-server  # Full profile
```

**AMD:**
```bash
rocm-smi --showmeminfo all
rocprof --stats ./rullur-server
```

---

## Common Bottlenecks

### GPU Memory Limited

**Symptom:** Out of memory errors

**Solution:**
1. Use quantization
2. Reduce batch size
3. Reduce sequence length
4. Use smaller model

### CPU-Bound (GPU)

**Symptom:** Low GPU utilization (<70%)

**Solution:**
1. Increase batch size
2. Check for CPU preprocessing bottlenecks
3. Use async tokenization

### Memory Bandwidth Limited

**Symptom:** GPU utilization ~50-70%, not improving with batch size

**Solution:**
1. Use INT4 quantization (reduces memory reads)
2. This is often the fundamental limit for LLM inference

### I/O Limited

**Symptom:** High latency spikes, variable performance

**Solution:**
1. Use SSD for model storage
2. Pre-load models at startup
3. Use SafeTensors format

---

## Benchmarking

### Simple Benchmark

```bash
# Generate 100 tokens, measure time
time curl -X POST http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama-2-7b",
    "prompt": "Hello",
    "max_tokens": 100
  }'
```

### Load Testing

```bash
# Using wrk (install: apt install wrk)
wrk -t4 -c16 -d30s -s post.lua http://localhost:8000/v1/completions
```

**post.lua:**
```lua
wrk.method = "POST"
wrk.headers["Content-Type"] = "application/json"
wrk.body = '{"model":"llama-2-7b","prompt":"Hello","max_tokens":50}'
```

---

## Best Practices Summary

1. **Start with defaults, then tune**
2. **Measure before and after changes**
3. **Tune one parameter at a time**
4. **Match configuration to workload**
5. **Monitor production metrics**
6. **Use quantization for large models**
7. **Size hardware appropriately**

---

## Next Steps

- [Benchmarks](benchmarks.md) - Reference performance data
- [Backends](../backends/index.md) - Backend-specific optimization
- [Monitoring](../deployment/monitoring.md) - Track performance
