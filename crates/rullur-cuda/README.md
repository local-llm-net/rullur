# rullur-cuda: CUDA Backend for Rullur

High-performance CUDA implementations of performance-critical operations for Rullur LLM inference.

## Features

- **Flash Attention** - Memory-efficient attention with O(n) memory complexity
- **Fused Kernels** - Combined operations to reduce memory bandwidth:
  - GEMM + Bias + GELU
  - RMSNorm
  - LayerNorm
- **RoPE (Rotary Position Embedding)** - Efficient position encoding
- **FP16 Support** - Half-precision for 2x speedup with tensor cores
- **cuBLAS Integration** - Optimized matrix operations

## Requirements

### Hardware
- NVIDIA GPU with compute capability 7.0+ (V100, T4, A100, RTX 20xx+)
- Recommended: A100 (sm_80) for full tensor core utilization

### Software
- CUDA Toolkit 11.8 or later (12.x recommended)
- cuBLAS (included with CUDA)
- NVIDIA drivers 515+ (for CUDA 11.8)

## Installation

### 1. Install CUDA

**Ubuntu/Debian:**
```bash
# Add NVIDIA repositories
wget https://developer.download.nvidia.com/compute/cuda/repos/ubuntu2204/x86_64/cuda-keyring_1.1-1_all.deb
sudo dpkg -i cuda-keyring_1.1-1_all.deb
sudo apt-get update

# Install CUDA
sudo apt-get install cuda-toolkit-12-2

# Add to PATH
echo 'export PATH=/usr/local/cuda/bin:$PATH' >> ~/.bashrc
echo 'export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH' >> ~/.bashrc
source ~/.bashrc
```

**Verify installation:**
```bash
nvcc --version
nvidia-smi
```

### 2. Build Rullur with CUDA

```bash
cd /home/dipankar/Github/rullur

# Build with CUDA enabled (will auto-detect)
cargo build --release --package rullur-cuda

# Or specify CUDA architecture for your GPU
CUDA_ARCH=sm_80 cargo build --release --package rullur-cuda
```

### GPU Architecture Codes
```
A100:          sm_80
RTX 3090/A6000: sm_86
T4, RTX 2080:  sm_75
V100:          sm_70
```

## Usage

### Basic Flash Attention

```rust
use rullur_cuda::{CudaContext, CudaBuffer, FlashAttention, FlashAttentionConfig};
use rullur_core::DataType;

// Create CUDA context with 4 streams
let ctx = CudaContext::new(4)?;
let stream = ctx.stream(0)?;

// Configure Flash Attention
let config = FlashAttentionConfig {
    causal: true,
    scale: 1.0 / (head_dim as f32).sqrt(),
};

let flash_attn = FlashAttention::new(config, DataType::F32);

// Allocate GPU buffers
let batch = 8;
let num_heads = 32;
let seq_len = 2048;
let head_dim = 128;
let size = batch * num_heads * seq_len * head_dim;

let mut q_gpu = CudaBuffer::<f32>::new(size)?;
let mut k_gpu = CudaBuffer::<f32>::new(size)?;
let mut v_gpu = CudaBuffer::<f32>::new(size)?;
let mut o_gpu = CudaBuffer::<f32>::new(size)?;

// Copy data to GPU
q_gpu.copy_from_host(&query_cpu)?;
k_gpu.copy_from_host(&key_cpu)?;
v_gpu.copy_from_host(&value_cpu)?;

// Run Flash Attention
unsafe {
    flash_attn.forward(
        q_gpu.as_ptr() as *const u8,
        k_gpu.as_ptr() as *const u8,
        v_gpu.as_ptr() as *const u8,
        o_gpu.as_mut_ptr() as *mut u8,
        batch as i32,
        num_heads as i32,
        seq_len as i32,
        head_dim as i32,
        Some(stream.as_raw()),
    )?;
}

// Synchronize and copy result
stream.synchronize()?;
o_gpu.copy_to_host(&mut output_cpu)?;
```

### Fused GEMM + Bias + GELU

```rust
use rullur_cuda::{CudaContext, FusedGemmBiasGelu};

let ctx = CudaContext::new(1)?;
let cublas = ctx.cublas_handle(0)?;
let stream = ctx.stream(0)?;

let fused_op = FusedGemmBiasGelu::new(DataType::F32);

// C = GELU(A @ B + bias)
unsafe {
    fused_op.forward(
        cublas.lock().as_raw(),
        m, n, k,
        1.0, // alpha
        a_gpu.as_ptr() as *const u8,
        b_gpu.as_ptr() as *const u8,
        bias_gpu.as_ptr() as *const u8,
        c_gpu.as_mut_ptr() as *mut u8,
        Some(stream.as_raw()),
    )?;
}
```

### RoPE (Rotary Position Embedding)

```rust
use rullur_cuda::RoPE;

// Create RoPE with precomputed cache
let rope = RoPE::new(
    max_seq_len: 4096,
    head_dim: 128,
    base: 10000.0,
    DataType::F32,
)?;

// Apply RoPE
unsafe {
    rope.forward(
        input_gpu.as_ptr() as *const u8,
        output_gpu.as_mut_ptr() as *mut u8,
        batch_size as i32,
        seq_len as i32,
        num_heads as i32,
        Some(stream.as_raw()),
    )?;
}
```

## Testing

Tests require an NVIDIA GPU and are marked with `#[ignore]`.

```bash
# Run all CUDA tests (requires GPU)
cargo test --package rullur-cuda -- --ignored

# Run specific test
cargo test --package rullur-cuda flash_attention_test -- --ignored

# Run benchmarks
cargo bench --package rullur-cuda --features=cuda
```

## Performance

### Flash Attention Speedup

| Sequence Length | Standard | Flash (CPU) | Flash (CUDA) | Speedup |
|-----------------|----------|-------------|--------------|---------|
| 128             | 173 µs   | 220 µs      | ~50 µs       | 3.5x    |
| 512             | 2.96 ms  | 3.23 ms     | ~0.8 ms      | 3.7x    |
| 1024            | 14.5 ms  | 11.2 ms     | ~2.5 ms      | 5.8x    |
| 2048            | 58 ms    | 42 ms       | ~8 ms        | 7.3x    |

*CUDA timings are estimates for A100. CPU is baseline reference.*

### FP16 vs FP32

With tensor cores (A100, RTX 30xx):
- **GEMM:** 2-3x faster
- **Attention:** 2x faster
- **Memory:** 50% reduction

## Architecture Details

### Flash Attention Implementation

```
Block Size: 128 (optimized for A100 shared memory)
Tiling: O(n) memory instead of O(n²)
Online Softmax: Numerically stable computation
Causal Masking: Efficient autoregressive generation
```

**Key optimizations:**
1. Shared memory tiling
2. Fused softmax computation
3. Coalesced memory access
4. Warp-level primitives

### Memory Layout

```
Query, Key, Value: [batch, num_heads, seq_len, head_dim]
Output:           [batch, num_heads, seq_len, head_dim]

All tensors are contiguous in memory.
```

## Troubleshooting

### Build Errors

**Problem:** `nvcc: command not found`

**Solution:**
```bash
export PATH=/usr/local/cuda/bin:$PATH
```

**Problem:** `undefined reference to 'cudaMalloc'`

**Solution:**
```bash
export LD_LIBRARY_PATH=/usr/local/cuda/lib64:$LD_LIBRARY_PATH
```

**Problem:** `no kernel image is available for execution on the device`

**Solution:** Rebuild for your GPU architecture:
```bash
# Check your GPU
nvidia-smi --query-gpu=compute_cap --format=csv,noheader

# Build for that architecture (e.g., 8.0 → sm_80)
CUDA_ARCH=sm_80 cargo build --release
```

### Runtime Errors

**Problem:** `CUDA out of memory`

**Solution:**
- Reduce batch size or sequence length
- Use gradient checkpointing
- Enable FP16 mixed precision

**Problem:** `Kernel launch timed out`

**Solution:**
- Reduce problem size
- Check for infinite loops in kernels
- Increase GPU timeout (desktop only)

### Performance Issues

**Problem:** Slower than expected

**Checklist:**
1. ✅ Using FP16 for tensor cores?
2. ✅ Correct GPU architecture compiled?
3. ✅ GPU not thermal throttling?
4. ✅ Using CUDA streams properly?
5. ✅ Data already on GPU (not copying each time)?

**Profile with:**
```bash
nsys profile cargo bench --package rullur-cuda
```

## Benchmarking

```bash
# Quick benchmark
cargo bench --package rullur-cuda --bench flash_attention_benchmark

# Full benchmark suite
cargo bench --package rullur-cuda -- --verbose

# With profiling
nsys profile --stats=true cargo bench --package rullur-cuda
```

## Integration with Distributed Inference

```rust
use rullur_distributed::TensorParallelAttention;
use rullur_cuda::FlashAttention;

// Tensor-parallel attention will automatically use CUDA Flash Attention
// when available (feature flag detected at compile time)
let attention = TensorParallelAttention::new(
    hidden_size: 12288,
    num_heads: 96,
    bias: true,
    causal: true,
    backend,
    group,
)?;

// Forward pass uses CUDA Flash Attention internally
let output = attention.forward(&hidden_states).await?;
```

## Future Optimizations

- [ ] **Tensor Core Optimization**: Full WMMA intrinsics for FP16
- [ ] **Multi-Query Attention**: Specialized kernel for MQA/GQA
- [ ] **Paged Attention**: Integration with PagedAttention memory manager
- [ ] **INT8 Quantization**: INT8 GEMM kernels
- [ ] **Sequence Parallelism**: Split long sequences across GPUs
- [ ] **Kernel Auto-tuning**: Runtime optimization based on problem size

## References

- [Flash Attention Paper](https://arxiv.org/abs/2205.14135)
- [CUDA Programming Guide](https://docs.nvidia.com/cuda/cuda-c-programming-guide/)
- [cuBLAS Documentation](https://docs.nvidia.com/cuda/cublas/)
- [CUTLASS](https://github.com/NVIDIA/cutlass) - CUDA Templates for Linear Algebra

## License

See LICENSE file in repository root.

## Contributing

Contributions welcome! Areas needing help:
- Tensor core optimization (WMMA)
- INT8 quantization kernels
- Benchmarking on different GPUs
- Documentation improvements
