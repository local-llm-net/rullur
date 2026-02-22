# Metal Backend

Use Apple Silicon GPUs for efficient inference on macOS.

## Overview

The Metal backend provides:

- **Unified Memory** - No CPU-GPU transfer overhead
- **Metal Performance Shaders** - Optimized operations
- **Neural Engine** - Hardware ML acceleration
- **Power Efficiency** - Excellent performance per watt

**Expected Performance:** 3-5x faster than CPU

## Requirements

### Hardware

| Requirement | Minimum | Recommended |
|-------------|---------|-------------|
| Chip | M1 | M2/M3 Pro/Max/Ultra |
| Unified Memory | 16 GB | 32+ GB |
| GPU Cores | 8 | 16+ |
| macOS | 13.0 (Ventura) | 14.0+ (Sonoma) |

### Supported Chips

| Chip | GPU Cores | Memory BW | Expected Performance |
|------|-----------|-----------|---------------------|
| M1 | 8 | 68 GB/s | 20-30 tok/s |
| M1 Pro | 16 | 200 GB/s | 30-40 tok/s |
| M1 Max | 32 | 400 GB/s | 40-60 tok/s |
| M1 Ultra | 64 | 800 GB/s | 60-90 tok/s |
| M2 | 10 | 100 GB/s | 25-35 tok/s |
| M2 Pro | 19 | 200 GB/s | 35-50 tok/s |
| M2 Max | 38 | 400 GB/s | 50-70 tok/s |
| M2 Ultra | 76 | 800 GB/s | 70-100 tok/s |
| M3 | 10 | 100 GB/s | 30-40 tok/s |
| M3 Pro | 18 | 150 GB/s | 40-55 tok/s |
| M3 Max | 40 | 400 GB/s | 60-80 tok/s |

## Installation

### Prerequisites

No additional installation required. Metal is included with macOS.

**Verify:**

```bash
# Check GPU info
system_profiler SPDisplaysDataType

# Check Metal support
swift -e 'import Metal; print(MTLCreateSystemDefaultDevice()!)'
```

### Build Rullur with Metal

```bash
cargo build --release --features metal
```

## Configuration

### Basic Configuration

```toml
[runtime]
backend = "metal"
max_batch_size = 8
max_seq_len = 4096
```

### Memory Configuration

Apple Silicon uses unified memory:

```toml
[runtime]
backend = "metal"
# Memory is shared between CPU and GPU
# No separate GPU memory configuration needed
```

## Features

### Unified Memory Architecture

```
Traditional GPU:
  CPU RAM → [PCIe Transfer] → GPU VRAM → Compute

Apple Silicon:
  Unified Memory → Compute (no transfer)

Benefit: Zero copy overhead, larger effective memory
```

### Metal Performance Shaders

Optimized GPU operations:
- Matrix multiplication (MPSMatrixMultiplication)
- Attention computation
- Normalization layers

### Neural Engine (ANE)

Hardware ML accelerator (when supported):
- Offloads compatible operations
- Improved power efficiency

## Performance

### Llama 2 7B Performance

| Chip | Memory | FP16 tok/s | INT4 tok/s |
|------|--------|------------|------------|
| M1 (16GB) | 16 GB | 20-25 | 35-45 |
| M1 Max (32GB) | 32 GB | 40-50 | 70-90 |
| M2 Pro (32GB) | 32 GB | 35-45 | 60-80 |
| M2 Max (64GB) | 64 GB | 50-65 | 90-120 |
| M3 Max (48GB) | 48 GB | 55-70 | 100-130 |

### Large Model Support

| Model | Required Memory | Best Chip |
|-------|-----------------|-----------|
| 7B FP16 | 14 GB | Any M1/M2/M3 |
| 7B INT4 | 4 GB | Any M1/M2/M3 |
| 13B FP16 | 26 GB | M1/M2/M3 Max |
| 13B INT4 | 7 GB | Any M1/M2/M3 |
| 34B INT4 | 17 GB | M1/M2/M3 Max |
| 70B INT4 | 35 GB | M2/M3 Ultra |

## Unified Memory Benefits

### No Transfer Overhead

```
NVIDIA GPU workflow:
  Load weights → Copy to VRAM → Inference → Copy results

Apple Silicon workflow:
  Load weights → Inference

Benefit: Faster startup, lower latency
```

### Memory Efficiency

```
NVIDIA (7B model):
  System RAM: 16 GB (for loading)
  GPU VRAM: 14 GB (for inference)
  Total: 30 GB needed

Apple Silicon (7B model):
  Unified Memory: 14 GB (shared)
  Total: 14 GB needed
```

## Best Practices

### 1. Maximize Unified Memory

Get a Mac with maximum memory configuration:

| Use Case | Minimum Memory | Recommended |
|----------|----------------|-------------|
| 7B models | 16 GB | 32 GB |
| 13B models | 32 GB | 64 GB |
| 34B+ models | 64 GB | 96-128 GB |

### 2. Use Quantization

INT4 quantization allows larger models:

```toml
[quantization]
type = "gptq"
bits = 4
```

### 3. Optimize Batch Size

```toml
[runtime]
backend = "metal"
max_batch_size = 8   # Good balance for M1/M2
```

### 4. Monitor Performance

```bash
# View GPU usage
sudo powermetrics --samplers gpu_power -i 1000

# Activity Monitor
# GPU tab shows Metal usage
```

## Comparison with Other Backends

| Aspect | Metal | CUDA | ROCm |
|--------|-------|------|------|
| Platform | macOS only | Linux, Windows | Linux |
| Memory | Unified | Separate | Separate |
| Max Memory | 128 GB | 80 GB (H100) | 192 GB (MI300X) |
| Portability | MacBook/Mac | Desktop/Server | Desktop/Server |
| Power Efficiency | Excellent | Good | Good |
| Ecosystem | Growing | Mature | Growing |

## Troubleshooting

### Metal Not Available

```
error: Metal not supported
```

**Solutions:**

1. Check macOS version (13.0+)
2. Verify Apple Silicon Mac (not Intel)
3. Update macOS

### Out of Memory

```
error: Unified memory allocation failed
```

**Solutions:**

1. Close other applications
2. Use smaller model
3. Use quantization
4. Reduce batch size

### Slow Performance

**Check thermal throttling:**

```bash
# View temperature
sudo powermetrics --samplers thermal -i 1000
```

**Ensure adequate cooling** - Use laptop stand or external cooling

### Kernel Compilation Slow

First run compiles Metal shaders:

```
[INFO] Compiling Metal shaders...
```

This is normal on first use. Subsequent runs are faster.

## Development Notes

### Building for Specific Architecture

```bash
# Build for all Apple Silicon
cargo build --release --features metal --target aarch64-apple-darwin
```

### Testing

```bash
# Run with Metal backend
cargo run --release --features metal -- --config config.toml
```

## Next Steps

- [CPU Backend](cpu.md) - Fallback option
- [Performance Tuning](../performance/tuning.md) - Optimization
- [Quantization](../models/quantization.md) - Fit larger models
