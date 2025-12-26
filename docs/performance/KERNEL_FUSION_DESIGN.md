# Kernel Fusion Framework Design

## Overview

Kernel fusion combines multiple operations into a single kernel to reduce memory traffic and improve performance. This is critical for LLM inference where memory bandwidth is often the bottleneck.

## Motivation

### Memory Bandwidth Analysis

Current pipeline for typical transformer layer:
```
Input → RMSNorm → Write to memory → Read from memory → GEMM → Output
```

With fusion:
```
Input → RMSNorm+GEMM (fused) → Output
```

**Benefits:**
- Eliminates intermediate buffer allocation
- Reduces memory bandwidth by 30-40%
- Improves cache locality
- Reduces kernel launch overhead

### Expected Performance Gains

Based on hot path analysis:
- **RMSNorm + GEMM fusion**: 10-20% latency reduction
- **Overall inference**: 8-15% speedup

## Target Fusion Patterns

### Priority 1: RMSNorm + GEMM

**Pattern:** Common in attention and FFN layers
```rust
x_norm = rmsnorm(x, eps)
output = gemm(x_norm, weight)
```

**Fused version:**
```rust
output = rmsnorm_gemm_fused(x, weight, eps)
```

**Implementation strategy:**
- Compute RMSNorm row-by-row
- Immediately use normalized values for GEMM
- Keep normalized values in L1 cache
- SIMD-optimized throughout

### Priority 2: GEMM + Residual Add

**Pattern:** Attention output projection
```rust
projection = gemm(x, weight)
output = projection + residual
```

**Fused version:**
```rust
output = gemm_add_fused(x, weight, residual)
```

### Priority 3: Add + RMSNorm

**Pattern:** Pre-normalization in transformer blocks
```rust
x = x + residual
x_norm = rmsnorm(x)
```

**Fused version:**
```rust
x_norm = add_rmsnorm_fused(x, residual, eps)
```

## Architecture

### Module Structure

```
rullur-cpu/src/
├── simd/                    # Existing SIMD kernels
│   ├── gemm.rs
│   ├── avx2.rs
│   └── avx512.rs
├── fusion/                  # NEW: Kernel fusion
│   ├── mod.rs              # Fusion dispatcher
│   ├── rmsnorm_gemm.rs     # Fused RMSNorm+GEMM
│   ├── gemm_add.rs         # Fused GEMM+Add
│   ├── add_rmsnorm.rs      # Fused Add+RMSNorm
│   └── fallback.rs         # Non-fused fallback
└── ops.rs                   # Update to use fusion
```

### API Design

```rust
// Fusion module API
pub mod fusion {
    use ndarray::{ArrayView2, ArrayViewMut2};

    /// Fused RMSNorm + GEMM: output = gemm(rmsnorm(x), weight)
    pub fn rmsnorm_gemm_f32(
        x: ArrayView2<f32>,           // Input (batch, features)
        weight: ArrayView2<f32>,      // Weight matrix (features, out_features)
        output: ArrayViewMut2<f32>,   // Output (batch, out_features)
        eps: f32,                     // RMSNorm epsilon
        alpha: f32,                   // GEMM alpha
        beta: f32,                    // GEMM beta
    );

    /// Fused GEMM + Add: output = gemm(x, weight) + bias
    pub fn gemm_add_f32(
        x: ArrayView2<f32>,
        weight: ArrayView2<f32>,
        bias: ArrayView2<f32>,
        output: ArrayViewMut2<f32>,
        alpha: f32,
        beta: f32,
    );

    /// Fused Add + RMSNorm: output = rmsnorm(x + residual)
    pub fn add_rmsnorm_f32(
        x: ArrayView2<f32>,
        residual: ArrayView2<f32>,
        output: ArrayViewMut2<f32>,
        eps: f32,
    );
}
```

## Implementation Plan

### Phase 1: RMSNorm + GEMM (Priority)

**Algorithm:**
```
For each row i in input:
    1. Compute RMS: rms_i = sqrt(sum(x[i,:]^2) / n)
    2. Normalize: x_norm[i,:] = x[i,:] / (rms_i + eps)
    3. GEMM: output[i,:] = x_norm[i,:] @ weight
    4. Scale: output[i,:] *= alpha
```

**Key optimizations:**
- Process one row at a time (fits in L1 cache)
- Use SIMD for RMSNorm computation
- Use SIMD GEMM micro-kernels for each row
- No intermediate buffer allocation

**Pseudocode:**
```rust
#[target_feature(enable = "avx2")]
unsafe fn rmsnorm_gemm_avx2(
    x: ArrayView2<f32>,
    weight: ArrayView2<f32>,
    mut output: ArrayViewMut2<f32>,
    eps: f32,
    alpha: f32,
) {
    let (batch, n_in) = x.dim();
    let n_out = weight.ncols();

    for i in 0..batch {
        // 1. Compute RMS for row i (SIMD)
        let rms = compute_rms_simd(&x.row(i), eps);

        // 2. Fused normalize + GEMM for this row
        let mut acc = vec![0.0f32; n_out];

        for k in 0..n_in {
            let x_norm_k = x[[i, k]] / rms;  // Normalize on the fly

            // GEMM: acc += x_norm_k * weight[k, :]
            simd_axpy(x_norm_k, &weight.row(k), &mut acc);
        }

        // 3. Write output with alpha scaling (SIMD)
        simd_scale_write(alpha, &acc, &mut output.row_mut(i));
    }
}
```

### Phase 2: GEMM + Add

Simpler fusion - just eliminate separate add kernel:
```rust
// In GEMM kernel, add bias directly during write-back
for i in 0..m {
    for j in 0..n {
        output[[i, j]] = gemm_result[[i, j]] + bias[[i, j]];
    }
}
```

### Phase 3: Add + RMSNorm

Combine addition with normalization:
```rust
for i in 0..batch {
    // Compute sum of squares with addition
    let mut sum_sq = 0.0;
    for j in 0..n {
        let val = x[[i, j]] + residual[[i, j]];
        sum_sq += val * val;
    }

    let rms = (sum_sq / n + eps).sqrt();

    // Normalize
    for j in 0..n {
        let val = x[[i, j]] + residual[[i, j]];
        output[[i, j]] = val / rms;
    }
}
```

## Performance Expectations

### RMSNorm + GEMM Fusion

**Baseline (unfused):**
- RMSNorm: 24.6 µs (16x4096)
- Memory write: ~5 µs
- Memory read: ~5 µs
- GEMM: 371 µs (depends on output size)
- **Total overhead**: ~35 µs

**Fused:**
- RMSNorm + GEMM: Same compute, but:
  - No intermediate allocation
  - Better cache locality
  - Reduced bandwidth
- **Expected savings**: 10-15 µs (30-40% of overhead)

**Impact on full inference:**
- Typical transformer has ~32 layers
- Each layer has 3-4 RMSNorm+GEMM sequences
- **Total savings**: 32 * 3 * 12 µs = ~1.2 ms per token
- **Overall speedup**: 8-12% for typical workloads

## Testing Strategy

### Unit Tests

1. **Correctness tests:**
   - Compare fused vs unfused results (should match within epsilon)
   - Test various matrix sizes
   - Test edge cases (small batches, odd dimensions)

2. **Performance tests:**
   - Benchmark fused vs unfused
   - Measure memory bandwidth savings
   - Profile cache behavior

### Benchmark Suite

```rust
// benches/fusion_benchmarks.rs

fn bench_rmsnorm_gemm_fused(c: &mut Criterion) {
    // Compare:
    // 1. Unfused: rmsnorm() + gemm()
    // 2. Fused: rmsnorm_gemm()

    for size in [(16, 4096, 4096), (32, 4096, 11008)] {
        bench_unfused(c, size);
        bench_fused(c, size);
    }
}
```

## Integration Points

### CPU Backend Integration

```rust
// In execute_micro_op or similar
match op.op_type {
    // Try fusion first
    MicroOpType::Sequence(ops) if can_fuse(&ops) => {
        execute_fused(ops, buffers)?;
    },

    // Fallback to individual ops
    _ => execute_normal(op, buffers)?,
}
```

### Fusion Detection

```rust
fn can_fuse(ops: &[MicroOp]) -> bool {
    matches!(
        (&ops[0].op_type, &ops[1].op_type),
        (MicroOpType::RmsNorm { .. }, MicroOpType::Gemm { .. })
    )
}
```

## Future Extensions

### Multi-op Fusion

Fuse entire transformer sub-blocks:
```
Input → Add → RMSNorm → GEMM → GELU → GEMM → Add → Output
```

### Quantized Fusion

Combine quantization with fusion:
- RMSNorm + Quantize + INT8 GEMM
- Even better memory savings

### Graph-level Optimization

- Automatic fusion pass in graph builder
- Detect fusion patterns at compile time
- Generate optimal execution plan

## Success Metrics

**Goals:**
- ✅ 10-20% latency reduction for RMSNorm+GEMM sequences
- ✅ 30-40% memory bandwidth reduction
- ✅ Zero correctness regression
- ✅ Automatic fallback for unsupported cases

**Measurements:**
- Latency benchmarks (Criterion)
- Memory bandwidth (perf counters)
- Cache hit rates
- End-to-end inference speedup

## References

- NVIDIA cuDNN: Uses extensive kernel fusion
- PyTorch JIT: Automatic fusion for common patterns
- TensorRT: Graph-level fusion optimization
- FlashAttention: Fusion-based attention optimization

## Timeline

- **Week 1**: Framework design + RMSNorm+GEMM scaffold
- **Week 2**: SIMD implementation + testing
- **Week 3**: Additional fusions + benchmarking
- **Week 4**: Integration + optimization

---

**Status:** Design phase ✅
**Next:** Implement RMSNorm+GEMM fusion
