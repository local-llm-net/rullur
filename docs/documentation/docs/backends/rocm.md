# ROCm Backend

Use AMD GPUs for high-performance inference.

## Overview

The ROCm backend provides:

- **HIP Kernels** - CUDA-like programming model
- **Flash Attention** - Optimized for AMD HBM
- **rocBLAS** - Optimized matrix operations
- **FP16/INT8** - Mixed precision support

**Expected Performance:** 4-8x faster than CPU

## Requirements

### Hardware

| Requirement | Minimum | Recommended |
|-------------|---------|-------------|
| GPU | Vega (gfx900) | RDNA 2/3, CDNA |
| VRAM | 8 GB | 16+ GB |
| Driver | AMDGPU | Latest |

### Supported GPUs

**Consumer (RDNA):**

| GPU | Architecture | VRAM | Expected Performance |
|-----|--------------|------|---------------------|
| RX 6800 | RDNA 2 | 16 GB | 50-70 tok/s |
| RX 6900 XT | RDNA 2 | 16 GB | 60-80 tok/s |
| RX 7900 XTX | RDNA 3 | 24 GB | 80-100 tok/s |

**Data Center (CDNA):**

| GPU | Architecture | VRAM | Memory BW | Expected Performance |
|-----|--------------|------|-----------|---------------------|
| MI100 | CDNA 1 | 32 GB | 1.23 TB/s | 100-150 tok/s |
| MI210 | CDNA 2 | 64 GB | 1.6 TB/s | 150-200 tok/s |
| MI250X | CDNA 2 | 128 GB | 3.2 TB/s | 200-300 tok/s |
| MI300X | CDNA 3 | 192 GB | 5.3 TB/s | 300-400 tok/s |

### Software

| Requirement | Version |
|-------------|---------|
| ROCm | 5.0+ (6.0 recommended) |
| hipBLAS | Included with ROCm |
| Linux Kernel | 5.15+ |

## Installation

### Install ROCm

**Ubuntu 22.04:**

```bash
# Add ROCm repository
wget https://repo.radeon.com/amdgpu-install/6.0/ubuntu/jammy/amdgpu-install_6.0.60000-1_all.deb
sudo apt install ./amdgpu-install_6.0.60000-1_all.deb

# Install ROCm
sudo amdgpu-install --usecase=rocm

# Add user to groups
sudo usermod -a -G render,video $USER

# Reboot
sudo reboot
```

**Verify Installation:**

```bash
rocm-smi
hipcc --version
```

### Build Rullur with ROCm

```bash
cargo build --release --features rocm
```

## Configuration

### Basic Configuration

```toml
[runtime]
backend = "rocm"
max_batch_size = 16
max_seq_len = 4096
```

### GPU Selection

```toml
[runtime]
backend = "rocm"
gpu_devices = [0]      # Use GPU 0
```

### Environment

```bash
# Select specific GPU
HIP_VISIBLE_DEVICES=0 cargo run --bin rullur-server -- --config config.toml
```

## Features

### Flash Attention (HIP)

AMD-optimized Flash Attention:

```cpp
// Wavefront size: 64 (vs CUDA warp: 32)
// Optimized for HBM bandwidth
```

| Sequence Length | Memory (Standard) | Memory (Flash) |
|-----------------|-------------------|----------------|
| 1024 | 4 GB | 100 MB |
| 2048 | 16 GB | 200 MB |
| 4096 | 64 GB | 400 MB |

### rocBLAS Integration

Optimized matrix operations:

- Uses AMD's rocBLAS library
- Tuned for CDNA architecture
- FP16 and INT8 support

### INT8 Quantization

Hardware INT8 support on MI200/MI300:

```toml
[quantization]
type = "gptq"
bits = 8
```

## Performance

### Llama 2 7B Performance

| GPU | VRAM | FP16 tok/s | INT4 tok/s |
|-----|------|------------|------------|
| RX 6800 | 16 GB | 40-50 | 70-90 |
| RX 7900 XTX | 24 GB | 60-80 | 100-130 |
| MI210 | 64 GB | 100-150 | 180-220 |
| MI300X | 192 GB | 200-300 | 350-450 |

### Large Model Support

MI300X with 192 GB HBM3 can run:

- Llama 2 70B (FP16) without quantization
- Multiple large models simultaneously

## Multi-GPU

### Check Available GPUs

```bash
rocm-smi
```

### Configure Multiple GPUs

```toml
[runtime]
backend = "rocm"
gpu_devices = [0, 1]
```

### Tensor Parallelism

For models larger than single GPU VRAM:

```toml
[runtime]
backend = "rocm"
gpu_devices = [0, 1, 2, 3]
tensor_parallel = true
```

## Troubleshooting

### ROCm Not Found

```
error: ROCm not found
```

**Solutions:**

1. Verify ROCm installation:
   ```bash
   hipcc --version
   rocm-smi
   ```

2. Check environment:
   ```bash
   echo $ROCM_PATH
   export ROCM_PATH=/opt/rocm
   ```

3. Verify user permissions:
   ```bash
   groups | grep -E "render|video"
   ```

### GPU Not Detected

```
error: No AMD GPUs found
```

**Solutions:**

1. Check hardware detection:
   ```bash
   lspci | grep -i amd
   rocminfo
   ```

2. Load kernel module:
   ```bash
   sudo modprobe amdgpu
   ```

3. Check driver:
   ```bash
   dmesg | grep -i amdgpu
   ```

### Out of Memory

```
HIP out of memory
```

**Solutions:**

1. Use quantization:
   ```toml
   [quantization]
   type = "gptq"
   bits = 4
   ```

2. Reduce batch size
3. Reduce sequence length

### Performance Lower Than Expected

**Check GPU clocks:**
```bash
rocm-smi --showclocks
```

**Set performance mode:**
```bash
sudo rocm-smi --setperformancelevel high
```

## Best Practices

### 1. Use Latest ROCm

AMD frequently improves ROCm performance:

```bash
# Check current version
rocm-smi --showversion

# Upgrade
sudo amdgpu-install --usecase=rocm --upgrade
```

### 2. Monitor GPU Status

```bash
# Real-time monitoring
watch -n 1 rocm-smi

# Detailed metrics
rocm-smi --showmeminfo all
```

### 3. Optimize for Architecture

| Architecture | Recommended Settings |
|--------------|---------------------|
| RDNA 2/3 | max_batch_size = 8-16 |
| CDNA (MI) | max_batch_size = 16-32 |

### 4. Use HBM Efficiently

MI series GPUs have high memory bandwidth:

```toml
[runtime]
backend = "rocm"
max_batch_size = 32    # Higher batch utilizes HBM better
```

## Docker with ROCm

```bash
# Run with AMD GPU
docker run --device=/dev/kfd --device=/dev/dri \
  --group-add video \
  -p 8000:8000 \
  -v ./models:/models:ro \
  rullur:rocm
```

## Comparison: ROCm vs CUDA

| Aspect | ROCm | CUDA |
|--------|------|------|
| Vendor | AMD | NVIDIA |
| API | HIP | CUDA |
| Ecosystem | Growing | Mature |
| Software Support | Good | Excellent |
| Price/Performance | Better | Standard |
| Enterprise (MI300X) | Competitive | Standard |

## Next Steps

- [CUDA Backend](cuda.md) - NVIDIA alternative
- [Performance Tuning](../performance/tuning.md) - Optimization
- [Quantization](../models/quantization.md) - Memory reduction
