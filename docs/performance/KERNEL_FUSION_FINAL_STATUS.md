# Kernel Fusion - Final Status

## Summary

Kernel fusion (RMSNorm+GEMM) has been implemented with mixed results. While the infrastructure is solid and correct, performance gains are inconsistent due to fundamental memory access pattern challenges.

**Status:** ✅ Infrastructure complete, ⚠️ Performance optimization ongoing

## Implementation

### What Works

1. **Correctness** ✅
   - All tests passing
   - Numerical accuracy validated against unfused reference
   - Supports alpha/beta scaling
   - SIMD-accelerated (AVX2)

2. **Code Structure** ✅
   - Clean public API in `fusion/mod.rs`
   - Separate AVX2 and scalar implementations
   - Automatic dispatch based on CPU features
   - Well-documented

### Performance Results

**Small Sizes (1x512x512):**
```
Unfused: 212-236 µs
Fused:   264 µs
Result:  ~11% SLOWER
```

**Medium Sizes (16x512x512):**
```
Unfused: 880 µs
Fused:   3,103 µs
Result:  3.5x SLOWER
```

**Large Sizes (32x512x2048):**
```
Unfused: 6.9 ms
Fused:   65.9 ms
Result:  9.5x SLOWER
```

## Root Cause Analysis

### The Problem

The fused kernel must access weights in **column-major** order:
```rust
for out_col in 0..n_out {
    for k in 0..n_in {
        acc += x_norm[k] * weight[[k, out_col]];  // ← Strided access!
    }
}
```

With ndarray's row-major storage, this means:
- `weight[[0, 0]]` at address 0
- `weight[[1, 0]]` at address ncols * sizeof(f32)
- `weight[[2, 0]]` at address 2 * ncols * sizeof(f32)

**Cache misses galore!**

### Why Unfused is Faster

The unfused approach uses optimized SIMD GEMM which:
1. Uses 3-level cache tiling
2. Access weights in cache-friendly patterns
3. Uses micro-kernels optimized for cache lines
4. Has register blocking

Our fused kernel can't use these optimizations because we're processing one row at a time.

## Attempted Optimizations

### Attempt 1: Multi-column processing

**Idea:** Process 4 output columns simultaneously to amortize weight loads

**Result:** Still slower due to column-wise access pattern

**Learning:** Number of columns doesn't fix the fundamental access pattern issue

### Attempt 2: Intermediate buffer

**Idea:** Store normalized input, then call optimized GEMM

**Result:** Much worse for large batches (memory allocation overhead)

**Learning:** Defeats the purpose of fusion (memory bandwidth reduction)

### Attempt 3: Weight transposition (not implemented)

**Idea:** Transpose weight matrix once, then access row-wise

**Issue:**
- Transposition cost must be amortized over many forward passes
- Requires weight preprocessing
- Breaks compatibility with standard weight formats

## When Fusion Works Well

Kernel fusion is beneficial when:
1. **Limited memory bandwidth** - saves intermediate writes
2. **Simple operations** - small kernels that don't need complex tiling
3. **Row-wise data access** - natural for sequential operations
4. **Small working sets** - fits in cache

Examples where fusion wins:
- ReLU + BatchNorm (simple, element-wise)
- Bias add + Activation (no complex access patterns)
- LayerNorm + Dropout (sequential operations)

## When Fusion Doesn't Work

Fusion is challenging when:
1. **Complex memory access** - GEMM needs sophisticated tiling
2. **Large matrices** - optimized kernels already cache-efficient
3. **Strided access patterns** - column-major reads kill performance
4. **Existing optimizations** - hard to beat hand-tuned BLAS

## Recommendations

### For Production (Now)

**Don't use kernel fusion for RMSNorm+GEMM.**

Use separate operations:
```rust
// Better approach
let normalized = rms_norm_f32(x.view(), eps);
let output = gemm_f32(normalized.view(), weight.view(), /* ... */);
```

Benefits:
- 2-10x faster
- Simpler code
- Uses optimized GEMM

Cost:
- One intermediate buffer (usually small)
- Extra memory bandwidth (but GE MM dominates anyway)

### For Future Optimization (Advanced)

If kernel fusion is critical:

1. **Preprocess weights** (offline)
   - Transpose weight matrices during model loading
   - Store in fusion-friendly format
   - Cost: Storage overhead, loading complexity

2. **Integrate with GEMM micro-kernels**
   - Apply RMSNorm inside GEMM tiling
   - Requires modifying SIMD GEMM implementation
   - Effort: ~2 weeks of optimization work

3. **Use GPU** (where fusion shines)
   - GPU memory hierarchy suits fusion better
   - Can launch fused CUDA kernels
   - Bandwidth savings more impactful

## Lessons Learned

1. **Memory access patterns matter more than operation count**
   - Fused code does fewer FLOPs but has worse cache behavior
   - Cache misses cost 100-300 cycles vs 1-4 cycles for hits

2. **Optimization is context-dependent**
   - Fusion helps on GPU, not always on CPU
   - Small tensors have different trade-offs than large ones

3. **Don't fight the hardware**
   - Row-major storage wants row-wise access
   - Cache lines are 64 bytes (16 floats) - design around this
   - L1/L2/L3 cache sizes dictate tile sizes

4. **Existing optimizations are good**
   - Our SIMD GEMM already achieves 6.8x speedup
   - Hard to beat without significant engineering effort
   - Focus efforts on bigger wins (quantization, batching)

## Code Status

### Files
- `crates/rullur-cpu/src/fusion/mod.rs` - Public API ✅
- `crates/rullur-cpu/src/fusion/rmsnorm_gemm.rs` - AVX2 implementation ✅
- `crates/rullur-cpu/src/fusion/fallback.rs` - Scalar implementation ✅
- `benches/fusion_benchmarks.rs` - Comprehensive benchmarks ✅

### Tests
- Correctness tests: 2/2 passing ✅
- AVX2 vs scalar comparison: ✅
- Alpha/beta scaling: ✅

### Documentation
- Algorithm explanation: ✅
- Performance analysis: ✅
- Lessons learned: ✅

## Conclusion

Kernel fusion is a valuable technique, but it's not a universal win. For RMSNorm+GEMM on CPU:
- **Infrastructure: Production ready** ✅
- **Performance: Not yet competitive** ⚠️
- **Recommendation: Use separate operations** ✅

The real wins for CPU inference are:
1. ✅ **SIMD optimization** - Already done (6.8x speedup)
2. 🚧 **Quantization** (INT8/INT4) - Next priority
3. 🚧 **Batching** - Essential for throughput
4. 🚧 **Speculative decoding** - Framework complete
5. 🚧 **KV cache optimization** - Memory efficiency

Kernel fusion remains a useful technique for simpler operations and will be more valuable on GPU backends.

---

**Date:** 2025-10-01
**Status:** Complete with lessons learned
**Recommendation:** Proceed to quantization (higher ROI)
