# Kernel Fusion

**Status:** Framework Complete, Performance Optimization Ongoing
**Last Updated:** February 2026

---

## Overview

Kernel fusion combines multiple operations into a single kernel to reduce memory traffic and improve performance. This document covers the design, implementation, and performance analysis of kernel fusion in Rullur.

---

## Motivation

### Memory Bandwidth Analysis

Without fusion:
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

---

## Target Fusion Patterns

### Priority 1: RMSNorm + GEMM

Most common in attention and FFN layers:
```rust
x_norm = rmsnorm(x, eps)
output = gemm(x_norm, weight)
// Fused:
output = rmsnorm_gemm_fused(x, weight, eps)
```

### Priority 2: GEMM + Residual Add

Common in attention output projection:
```rust
projection = gemm(x, weight)
output = projection + residual
// Fused:
output = gemm_add_fused(x, weight, residual)
```

### Priority 3: Add + RMSNorm

Pre-normalization in transformer blocks:
```rust
x = x + residual
x_norm = rmsnorm(x)
// Fused:
x_norm = add_rmsnorm_fused(x, residual, eps)
```

---

## Implementation

### Module Structure

```
rullur-cpu/src/fusion/
├── mod.rs              # Public API and dispatch
├── rmsnorm_gemm.rs     # AVX2 fused kernel
└── fallback.rs         # Scalar reference
```

### API

```rust
pub fn rmsnorm_gemm_f32(
    x: ArrayView2<f32>,           // Input (batch, features)
    weight: ArrayView2<f32>,      // Weight matrix
    output: ArrayViewMut2<f32>,   // Output
    eps: f32,                     // RMSNorm epsilon
    alpha: f32,                   // GEMM alpha
    beta: f32,                    // GEMM beta
);
```

### Features Implemented

- Scalar fallback implementation
- AVX2 SIMD implementation
- Automatic dispatch (AVX2 → Scalar)
- Eliminates intermediate buffer allocation
- Alpha/beta support for accumulation
- Row-by-row processing for cache locality
- All correctness tests passing

---

## Performance Results

### Benchmark Data

| Size | Unfused | Fused | Result |
|------|---------|-------|--------|
| 1x512x512 | 212-236 µs | 264 µs | 11% slower |
| 16x512x512 | 880 µs | 3,103 µs | 3.5x slower |
| 32x512x2048 | 6.9 ms | 65.9 ms | 9.5x slower |

### Root Cause

The fused kernel accesses weights column-wise:
```rust
for out_col in 0..n_out {
    for k in 0..n_in {
        acc += x_norm[k] * weight[[k, out_col]];  // Strided access!
    }
}
```

With row-major storage, this causes severe cache misses.

### Why Unfused is Faster

The optimized unfused GEMM uses:
- 3-level cache tiling
- Cache-friendly row-major access patterns
- 8x8 micro-kernels with register blocking
- FMA instructions throughout

---

## When Fusion Works Well

Fusion is beneficial for:
- **Simple operations** - element-wise ops without complex tiling
- **Row-wise data access** - natural for sequential operations
- **Small working sets** - fits in L1/L2 cache
- **GPU backends** - memory hierarchy suits fusion better

Examples:
- ReLU + BatchNorm
- Bias add + Activation
- LayerNorm + Dropout

### When Fusion Doesn't Work

Fusion is challenging for:
- **Complex memory access** - GEMM needs sophisticated tiling
- **Large matrices** - optimized kernels already cache-efficient
- **Strided access patterns** - column-major reads
- **Existing optimizations** - hard to beat hand-tuned BLAS

---

## Recommendations

### For Production (Now)

**Use separate operations:**
```rust
let normalized = rms_norm_f32(x.view(), eps);
let output = gemm_f32(normalized.view(), weight.view(), ...);
```

Benefits: 2-10x faster, simpler code, uses optimized GEMM.

### For Future Optimization

1. **Weight transposition** - Transpose during model loading
2. **Integrate with GEMM micro-kernels** - Apply RMSNorm inside GEMM tiling
3. **GPU implementation** - Fusion shines on GPU backends

---

## Lessons Learned

1. **Memory access patterns matter more than operation count**
   - Cache misses cost 100-300 cycles vs 1-4 for hits

2. **Optimization is context-dependent**
   - Fusion helps on GPU, not always on CPU
   - Small tensors have different trade-offs than large ones

3. **Don't fight the hardware**
   - Row-major storage wants row-wise access
   - Design around cache line sizes (64 bytes = 16 floats)

4. **Existing optimizations are good**
   - SIMD GEMM achieves 6.8x speedup
   - Focus on higher-ROI optimizations (quantization, batching)

---

## Code Status

### Files
- `fusion/mod.rs` - Public API
- `fusion/rmsnorm_gemm.rs` - AVX2 implementation
- `fusion/fallback.rs` - Scalar implementation
- `benches/fusion_benchmarks.rs` - Benchmarks

### Tests
- All correctness tests passing (6/6)
- AVX2 vs scalar comparison verified
- Alpha/beta scaling verified

---

## Conclusion

| Aspect | Status |
|--------|--------|
| Framework | Production ready |
| Performance | Not yet competitive |
| Recommendation | Use separate operations |

The real wins for CPU inference are:
- SIMD optimization (done - 6.8x speedup)
- Quantization (INT8/INT4)
- Batching
- KV cache optimization

Kernel fusion remains valuable for simpler operations and GPU backends.

---

**Status:** Complete with lessons learned
**Recommendation:** Proceed to quantization (higher ROI)
