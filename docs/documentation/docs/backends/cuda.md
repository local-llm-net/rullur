# CUDA Backend

Use NVIDIA GPUs for high-performance inference.

## Overview

The CUDA backend provides:

- **Flash Attention** - 2x attention speedup
- **FP16 Mixed Precision** - 2x memory reduction
- **Fused Kernels** - Reduced memory bandwidth
- **Tensor Cores** - Hardware acceleration

**Expected Performance:** 4-10x faster than CPU

## Requirements

### Hardware

| Requirement | Minimum | Recommended |
|-------------|---------|-------------|
| GPU | Volta (CC 7.0) | Ampere/Ada (CC 8.0+) |
| VRAM | 8 GB | 16+ GB |
| Driver | 520+ | 535+ |

### Supported GPUs

**Consumer:**
- RTX 3060, 3070, 3080, 3090
- RTX 4060, 4070, 4080, 4090

**Data Center:**
- A100 (40GB/80GB)
- A10, A30
- H100
- L40S

### Software

| Requirement | Version |
|-------------|---------|
| CUDA Toolkit | 11.8+ (12.x recommended) |
| cuBLAS | Included with CUDA |
| cuDNN | 8.x (optional) |

## Installation

### Install CUDA Toolkit

**Ubuntu/Debian:**

```bash
# Add NVIDIA repository
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt update

# Install CUDA Toolkit
sudo apt install cuda-toolkit-12-2

# Add to PATH
echo 'export PATH=/usr/local/cuda/bin:$PATH' >> ~/.bashrc
echo 'export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH' >> ~/.bashrc
source ~/.bashrc
```

**Verify Installation:**

```bash
nvcc --version
nvidia-smi
```

### Build Rullur with CUDA

```bash
cargo build --release --features cuda
```

## Configuration

### Basic Configuration

```toml
[runtime]
backend = "cuda"
max_batch_size = 16
max_seq_len = 4096
```

### Multi-GPU Configuration

```toml
[runtime]
backend = "cuda"
gpu_devices = [0, 1]      # Use GPUs 0 and 1
max_batch_size = 32
```

### Memory Configuration

```toml
[runtime]
backend = "cuda"
gpu_memory_fraction = 0.9  # Use 90% of VRAM
```

## Features

### Flash Attention

Efficient attention implementation:

```
Traditional Attention: O(N²) memory
Flash Attention: O(N) memory

Sequence 2048: 16 GB → 200 MB
Speedup: ~2x
```

### FP16 Mixed Precision

Half-precision computation:

| Precision | Memory | Speed |
|-----------|--------|-------|
| FP32 | 14 GB (7B) | 1x |
| FP16 | 7 GB (7B) | 2x |

### Tensor Core Utilization

Automatic Tensor Core usage on supported GPUs:

| GPU | Tensor Cores | Benefit |
|-----|--------------|---------|
| RTX 3090 | 328 | 2x FP16 speedup |
| RTX 4090 | 512 | 2.5x FP16 speedup |
| A100 | 432 | 3x FP16 speedup |
| H100 | 456 | 4x FP16/FP8 speedup |

## Performance

### Llama 2 7B Performance

| GPU | VRAM | FP16 tok/s | INT4 tok/s |
|-----|------|------------|------------|
| RTX 3060 12GB | 12 GB | 35-45 | 60-80 |
| RTX 3090 | 24 GB | 60-80 | 100-130 |
| RTX 4090 | 24 GB | 80-120 | 150-180 |
| A100 40GB | 40 GB | 100-150 | 180-220 |
| H100 80GB | 80 GB | 150-200 | 250-300 |

### Llama 2 70B Performance

| GPU | Configuration | tok/s |
|-----|---------------|-------|
| A100 80GB | Single GPU, INT4 | 20-30 |
| 2x A100 80GB | Tensor Parallel | 35-50 |
| H100 80GB | Single GPU, INT4 | 35-45 |

## Multi-GPU

### Automatic Detection

```bash
# Check available GPUs
nvidia-smi -L
```

### Specify GPUs

```toml
[runtime]
backend = "cuda"
gpu_devices = [0]        # Single GPU
# or
gpu_devices = [0, 1]     # Two GPUs
```

### Environment Variable

```bash
CUDA_VISIBLE_DEVICES=0,1 cargo run --bin rullur-server -- --config config.toml
```

## Troubleshooting

### CUDA Not Found

```
error: CUDA not found
```

**Solutions:**

1. Verify CUDA installation:
   ```bash
   nvcc --version
   ```

2. Check PATH:
   ```bash
   echo $PATH | grep cuda
   ```

3. Set CUDA_HOME:
   ```bash
   export CUDA_HOME=/usr/local/cuda
   ```

### Out of Memory

```
CUDA out of memory
```

**Solutions:**

1. Use quantization:
   ```toml
   [quantization]
   type = "gptq"
   bits = 4
   ```

2. Reduce batch size:
   ```toml
   [runtime]
   max_batch_size = 4
   ```

3. Reduce sequence length:
   ```toml
   [runtime]
   max_seq_len = 2048
   ```

4. Use smaller model

### Driver Mismatch

```
CUDA driver version is insufficient
```

**Solutions:**

1. Update GPU driver:
   ```bash
   sudo apt update
   sudo apt install nvidia-driver-535
   sudo reboot
   ```

2. Use compatible CUDA version

### Compute Capability Error

```
GPU compute capability 6.1 is not supported
```

**Solution:** Use a newer GPU (CC 7.0+) or CPU backend.

## Best Practices

### 1. Match Batch Size to VRAM

| VRAM | Recommended Batch (7B) |
|------|------------------------|
| 8 GB | 1-2 |
| 16 GB | 4-8 |
| 24 GB | 8-16 |
| 40 GB | 16-32 |

### 2. Use Quantization for Large Models

```toml
# 70B model on single 24GB GPU
[quantization]
type = "gptq"
bits = 4
```

### 3. Monitor GPU Usage

```bash
# Real-time monitoring
watch -n 1 nvidia-smi

# Detailed stats
nvidia-smi dmon
```

### 4. Optimize Power Settings

```bash
# Maximum performance
sudo nvidia-smi -pm 1
sudo nvidia-smi -pl 350  # Adjust to GPU TDP
```

## Docker with CUDA

```bash
# Run with GPU support
docker run --gpus all \
  -p 8000:8000 \
  -v ./models:/models:ro \
  rullur:cuda

# Specific GPU
docker run --gpus '"device=0"' \
  -p 8000:8000 \
  -v ./models:/models:ro \
  rullur:cuda
```

## Next Steps

- [ROCm Backend](rocm.md) - AMD GPU alternative
- [Performance Tuning](../performance/tuning.md) - Optimization
- [Quantization](../models/quantization.md) - Memory reduction
