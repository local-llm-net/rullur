# CPU Backend

The CPU backend provides cross-platform inference using SIMD optimizations.

## Overview

The CPU backend is:

- **Always available** - No GPU required
- **SIMD optimized** - Uses AVX2, AVX-512, NEON
- **Cross-platform** - Linux, macOS, Windows
- **Good for development** - Easy setup

## Configuration

```toml
[runtime]
backend = "cpu"
num_threads = 8      # CPU threads for inference
max_batch_size = 4   # Lower than GPU
max_seq_len = 2048
```

## SIMD Optimizations

### Instruction Sets

| Instruction Set | Platform | Performance |
|-----------------|----------|-------------|
| AVX2 | Intel/AMD x86_64 | Baseline |
| AVX-512 | Intel Ice Lake+, AMD Zen 4+ | 1.5-2x faster |
| NEON | ARM (Apple Silicon, AWS Graviton) | Baseline (ARM) |

### Automatic Detection

Rullur automatically detects and uses the best available SIMD instructions:

```
[INFO] CPU features: AVX2, FMA, AVX-512F, AVX-512BW
[INFO] Using AVX-512 optimized kernels
```

### Build Optimizations

Enable native CPU optimizations:

```bash
# Build for your specific CPU
RUSTFLAGS="-C target-cpu=native" cargo build --release

# Or specify instruction set
RUSTFLAGS="-C target-feature=+avx2,+fma" cargo build --release
```

## Thread Configuration

### Setting Thread Count

```toml
[runtime]
num_threads = 8
```

Or via environment variable:

```bash
RULLUR_THREADS=8 cargo run --bin rullur-server -- --config config.toml
```

### Optimal Thread Count

| Model Size | Recommended Threads |
|------------|---------------------|
| 1-3B | 4 |
| 7B | 8 |
| 13B | 12-16 |
| 34B+ | All available |

**Rule of thumb:** Use physical cores, not hyperthreads.

```bash
# Get physical core count
# Linux
nproc --all

# macOS
sysctl -n hw.physicalcpu
```

## Performance Tuning

### Memory Alignment

Ensure memory is aligned for SIMD operations:

```toml
[runtime]
# Rullur handles alignment automatically
```

### Batch Size

CPU performs best with smaller batch sizes:

```toml
[runtime]
max_batch_size = 4   # Optimal for CPU
```

### Context Window

Large context windows increase memory usage:

```toml
[runtime]
max_seq_len = 2048   # Balance quality vs memory
```

## Performance Expectations

### Llama 2 7B (FP16)

| CPU | Cores | Tokens/sec |
|-----|-------|------------|
| Intel i9-13900K | 8P+16E | 12-15 |
| AMD Ryzen 9 7950X | 16 | 10-14 |
| Apple M2 Max | 12 | 15-20 |
| AMD EPYC 7763 | 64 | 25-35 |
| Intel Xeon Gold 6330 | 28 | 15-20 |

### With Quantization (INT4)

| CPU | Cores | Tokens/sec |
|-----|-------|------------|
| Intel i9-13900K | 8P+16E | 25-35 |
| AMD Ryzen 9 7950X | 16 | 22-30 |
| Apple M2 Max | 12 | 30-40 |

## Memory Requirements

### Without Quantization (FP16)

| Model | RAM Required |
|-------|--------------|
| 7B | 14 GB |
| 13B | 26 GB |
| 34B | 68 GB |
| 70B | 140 GB |

### With Quantization (INT4)

| Model | RAM Required |
|-------|--------------|
| 7B | 4 GB |
| 13B | 7 GB |
| 34B | 17 GB |
| 70B | 35 GB |

## Platform-Specific Notes

### Linux

Best performance with:
- Kernel 5.10+
- glibc 2.31+
- jemalloc (optional, for memory efficiency)

```bash
# Check AVX support
cat /proc/cpuinfo | grep -E "avx2|avx512"
```

### macOS

Apple Silicon provides excellent CPU performance:

```bash
# Check CPU features
sysctl -a | grep machdep.cpu.features
```

### Windows

Use MSVC compiler for best performance:

```powershell
# Build with MSVC
cargo build --release
```

## Troubleshooting

### Slow Performance

1. **Check thread count:**
   ```toml
   [runtime]
   num_threads = 8  # Increase if too low
   ```

2. **Verify SIMD usage:**
   ```bash
   cargo run --release -- --log-level debug
   # Look for "Using AVX-512" or similar
   ```

3. **Use quantization:**
   ```toml
   [quantization]
   type = "gptq"
   bits = 4
   ```

### High Memory Usage

1. **Reduce batch size:**
   ```toml
   [runtime]
   max_batch_size = 2
   ```

2. **Reduce sequence length:**
   ```toml
   [runtime]
   max_seq_len = 1024
   ```

3. **Use quantized model**

### SIMD Not Detected

```bash
# Rebuild with explicit features
RUSTFLAGS="-C target-feature=+avx2" cargo build --release
```

## Comparison with GPU

| Aspect | CPU | GPU |
|--------|-----|-----|
| Setup | Easy | Requires drivers |
| Cost | Lower | Higher |
| Performance | 5-15 tok/s | 50-150 tok/s |
| Memory | System RAM | VRAM |
| Scaling | Limited | Parallel batches |

**When to use CPU:**
- Development and testing
- Small models (1-3B)
- Limited budget
- No GPU available

**When to use GPU:**
- Production workloads
- Large models (7B+)
- High throughput needed
- Low latency required

## Next Steps

- [CUDA Backend](cuda.md) - NVIDIA GPU acceleration
- [ROCm Backend](rocm.md) - AMD GPU acceleration
- [Metal Backend](metal.md) - Apple Silicon acceleration
- [Performance Tuning](../performance/tuning.md) - Optimization guide
