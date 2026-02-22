# Backends

Rullur supports multiple compute backends for running inference.

## Overview

| Backend | Platform | Hardware | Performance |
|---------|----------|----------|-------------|
| [CPU](cpu.md) | All | Intel, AMD, ARM | Baseline |
| [CUDA](cuda.md) | Linux, Windows | NVIDIA GPUs | Fastest |
| [ROCm](rocm.md) | Linux | AMD GPUs | Fast |
| [Metal](metal.md) | macOS | Apple Silicon | Fast |
| Vulkan | Cross-platform | Various GPUs | Good |

## Backend Selection

### Automatic Selection

Use `auto` to let Rullur choose the best available backend:

```toml
[runtime]
backend = "auto"
```

Selection priority:
1. CUDA (if available)
2. ROCm (if available)
3. Metal (if available)
4. Vulkan (if available)
5. CPU (always available)

### Manual Selection

Force a specific backend:

```toml
[runtime]
backend = "cuda"   # NVIDIA GPU
# or
backend = "rocm"   # AMD GPU
# or
backend = "metal"  # Apple Silicon
# or
backend = "cpu"    # CPU only
```

## Build Features

Enable GPU backends with Cargo features:

```bash
# CPU only (default)
cargo build --release

# NVIDIA CUDA
cargo build --release --features cuda

# AMD ROCm
cargo build --release --features rocm

# Apple Metal
cargo build --release --features metal

# Vulkan (cross-platform GPU)
cargo build --release --features vulkan

# Multiple backends
cargo build --release --features "cuda,vulkan"
```

## Performance Comparison

Approximate performance for Llama 2 7B:

| Backend | Tokens/sec | Relative |
|---------|------------|----------|
| CPU (AVX2) | 5-10 | 1x |
| CPU (AVX-512) | 10-15 | 1.5x |
| Vulkan | 20-30 | 3x |
| Metal (M2) | 30-40 | 5x |
| ROCm (RX 7900) | 50-80 | 8x |
| CUDA (RTX 4090) | 80-120 | 12x |
| CUDA (A100) | 100-150 | 15x |

*Performance varies based on model, batch size, and sequence length.*

## Hardware Requirements

### CPU

| Feature | Minimum | Recommended |
|---------|---------|-------------|
| Instruction Set | AVX2 | AVX-512 |
| Cores | 4 | 8+ |
| RAM | 16 GB | 32 GB |
| L3 Cache | 8 MB | 16+ MB |

### NVIDIA GPU

| Feature | Minimum | Recommended |
|---------|---------|-------------|
| Compute Capability | 7.0 | 8.0+ |
| VRAM | 8 GB | 16+ GB |
| CUDA Version | 11.8 | 12.0+ |
| Examples | RTX 3060 | RTX 4090, A100 |

### AMD GPU

| Feature | Minimum | Recommended |
|---------|---------|-------------|
| Architecture | Vega | RDNA 2/3, CDNA |
| VRAM | 8 GB | 16+ GB |
| ROCm Version | 5.0 | 6.0+ |
| Examples | RX 6800 | RX 7900 XTX, MI250 |

### Apple Silicon

| Feature | Minimum | Recommended |
|---------|---------|-------------|
| Chip | M1 | M2/M3 Pro/Max |
| Unified Memory | 16 GB | 32+ GB |
| GPU Cores | 8 | 16+ |

## Quick Reference

### Check Available Backends

```bash
# Build and check
cargo run --release --bin rullur-server -- --help

# Available backends shown in --backend option
```

### Verify GPU Detection

**NVIDIA:**
```bash
nvidia-smi
nvcc --version
```

**AMD:**
```bash
rocm-smi
hipcc --version
```

**Apple:**
```bash
# Metal is always available on macOS
system_profiler SPDisplaysDataType
```

## Next Steps

- [CPU Backend](cpu.md) - SIMD optimizations
- [CUDA Backend](cuda.md) - NVIDIA setup
- [ROCm Backend](rocm.md) - AMD setup
- [Metal Backend](metal.md) - Apple Silicon
