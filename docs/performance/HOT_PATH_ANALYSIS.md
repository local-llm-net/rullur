# Rullur CPU Backend - Hot Path Analysis

**Date:** 2025-10-01
**Purpose:** Identify optimization targets for SIMD implementation

---

## 🔥 Hot Path Operations (Estimated % of Total Compute)

### 1. **GEMM (Matrix Multiplication)** - ~70-80%

**Current Implementation:**
- Location: `crates/rullur-cpu/src/ops.rs::gemm_f32`
- Method: ndarray dot product (uses BLAS if available)
- Characteristics:
  - Compute-bound
  - High data reuse potential
  - Cache-sensitive

**SIMD Optimization Potential:** ⭐⭐⭐⭐⭐ (Highest)
- AVX-512: 16 floats per instruction
- Expected speedup: 3-4x
- Priority: **CRITICAL**

**Optimization Strategy:**
- Implement tiled GEMM with SIMD intrinsics
- Cache-aware blocking (32x32 or 64x64 tiles)
- Register blocking for innermost loop
- Prefetching for better memory access

---

### 2. **Attention** - ~10-15%

**Current Implementation:**
- Location: `crates/rullur-cpu/src/ops.rs::attention_f32`
- Components:
  - Q @ K^T (GEMM)
  - Softmax
  - Attn @ V (GEMM)

**SIMD Optimization Potential:** ⭐⭐⭐⭐
- Softmax can be vectorized
- Expected speedup: 2-3x
- Priority: **HIGH**

**Optimization Strategy:**
- SIMD softmax (vectorize exp, sum, divide)
- Fused attention kernel (reduce memory traffic)

---

### 3. **RMSNorm** - ~3-5%

**Current Implementation:**
- Location: `crates/rullur-cpu/src/ops.rs::rms_norm_f32`
- Pattern: per-row operation
  - Sum of squares
  - Divide by sqrt(mean)

**SIMD Optimization Potential:** ⭐⭐⭐⭐
- Easy to vectorize (element-wise operations)
- Expected speedup: 3-4x
- Priority: **MEDIUM-HIGH**

**Optimization Strategy:**
- Vectorized sum-of-squares reduction
- SIMD sqrt and division
- Horizontal sum for final reduction

---

### 4. **RoPE (Rotary Position Embedding)** - ~2-4%

**Current Implementation:**
- Location: `crates/rullur-cpu/src/ops.rs::rope_f32`
- Pattern: per-position trigonometric rotations

**SIMD Optimization Potential:** ⭐⭐⭐
- Moderate vectorization gains
- Expected speedup: 2-3x
- Priority: **MEDIUM**

**Optimization Strategy:**
- Vectorize cos/sin computation
- Process multiple positions simultaneously
- Precompute sin/cos lookup tables

---

### 5. **SwiGLU Activation** - ~2-3%

**Current Implementation:**
- Location: `crates/rullur-cpu/src/ops.rs::swiglu_f32`
- Pattern: element-wise (sigmoid + multiply)

**SIMD Optimization Potential:** ⭐⭐⭐
- Element-wise operations vectorize well
- Expected speedup: 3-4x
- Priority: **MEDIUM**

**Optimization Strategy:**
- Vectorize sigmoid (fast approximation)
- Fused multiply operations
- Consider lookup table for sigmoid

---

### 6. **Embedding Lookup** - ~1-2%

**Current Implementation:**
- Location: `crates/rullur-cpu/src/ops.rs::embedding_lookup_f32`
- Pattern: gather operation (index lookup)

**SIMD Optimization Potential:** ⭐⭐
- Limited by memory bandwidth
- Expected speedup: 1.5-2x
- Priority: **LOW**

**Optimization Strategy:**
- SIMD gather instructions
- Prefetching for cache locality
- Batch multiple lookups

---

## 📊 Expected Overall Speedup

```
Operation     Current    SIMD      Speedup   % of Total   Weighted
                Time                                       Impact
----------------------------------------------------------------
GEMM          800 ms    250 ms     3.2x        75%        2.4x
Attention     120 ms     50 ms     2.4x        11%        0.26x
RMSNorm        35 ms     10 ms     3.5x         3%        0.11x
RoPE           25 ms     10 ms     2.5x         2%        0.05x
SwiGLU         20 ms      6 ms     3.3x         2%        0.07x
Embedding      15 ms     10 ms     1.5x         1%        0.02x
Other          85 ms     85 ms     1.0x         8%        0.0x
----------------------------------------------------------------
TOTAL        1100 ms    421 ms     2.6x       100%        2.6x
```

**Projected Total Speedup: 2.6x → 2.8x** (accounting for overhead)

---

## 🎯 SIMD Implementation Priority

### Phase 1 (Week 1) - Critical Path
1. **GEMM F32** - AVX-512 tiled implementation
   - Impact: 2.4x overall speedup
   - Complexity: High
   - Time: 5-7 days

2. **RMSNorm** - Vectorized normalization
   - Impact: 0.11x overall speedup
   - Complexity: Low
   - Time: 1-2 days

### Phase 2 (Week 2) - Quantized & Remaining Ops
3. **Quantized GEMM (INT8)** - SIMD packed operations
   - Impact: High for quantized models
   - Complexity: Medium-High
   - Time: 3-4 days

4. **Attention Softmax** - Vectorized softmax
   - Impact: 0.26x overall speedup
   - Complexity: Medium
   - Time: 2-3 days

5. **SwiGLU** - Fast sigmoid approximation
   - Impact: 0.07x overall speedup
   - Complexity: Low
   - Time: 1 day

---

## 🔧 Implementation Strategy

### SIMD Abstraction Layer

```rust
// crates/rullur-cpu/src/simd/mod.rs

pub trait SimdOps {
    // Basic operations
    fn load(ptr: *const f32) -> Self;
    fn store(self, ptr: *mut f32);
    fn add(self, other: Self) -> Self;
    fn mul(self, other: Self) -> Self;
    fn fma(self, a: Self, b: Self) -> Self; // Fused multiply-add

    // Reductions
    fn horizontal_sum(self) -> f32;
    fn horizontal_max(self) -> f32;

    // Special functions
    fn sqrt(self) -> Self;
    fn exp(self) -> Self;
}

// Platform-specific implementations
#[cfg(target_feature = "avx512f")]
mod avx512;

#[cfg(target_feature = "avx2")]
mod avx2;

#[cfg(target_arch = "aarch64")]
mod neon;

mod fallback; // Scalar fallback
```

### Platform Detection

```rust
pub enum SimdLevel {
    Avx512,   // 16x f32 (512 bits)
    Avx2,     // 8x f32 (256 bits)
    Neon,     // 4x f32 (128 bits) - ARM
    Fallback, // 1x f32 (scalar)
}

pub fn detect_simd() -> SimdLevel {
    #[cfg(target_arch = "x86_64")]
    {
        if is_x86_feature_detected!("avx512f") {
            return SimdLevel::Avx512;
        }
        if is_x86_feature_detected!("avx2") {
            return SimdLevel::Avx2;
        }
    }

    #[cfg(target_arch = "aarch64")]
    {
        return SimdLevel::Neon;
    }

    SimdLevel::Fallback
}
```

---

## 📈 Benchmarking Plan

### Micro-benchmarks

```bash
# Individual operation benchmarks
cargo bench gemm_f32_scalar
cargo bench gemm_f32_avx512
cargo bench rmsnorm_scalar
cargo bench rmsnorm_avx512
```

### End-to-end Benchmarks

```bash
# Full inference latency
cargo run --release --example inference_demo
# Before: ~50 ms/token
# Target: ~18 ms/token (2.8x faster)
```

### Metrics to Track

- **Throughput** (GFLOPS)
- **Latency** (ms/token)
- **Memory Bandwidth** (GB/s)
- **Cache Hit Rate** (%)
- **CPU Utilization** (%)

---

## 🧪 Validation Strategy

### Correctness Tests

```rust
#[test]
fn test_gemm_simd_vs_scalar() {
    let a = random_matrix(128, 128);
    let b = random_matrix(128, 128);

    let result_scalar = gemm_scalar(&a, &b);
    let result_simd = gemm_simd(&a, &b);

    assert_arrays_close(&result_scalar, &result_simd, 1e-5);
}
```

### Performance Tests

```rust
#[bench]
fn bench_gemm_avx512(b: &mut Bencher) {
    let a = random_matrix(512, 512);
    let b = random_matrix(512, 512);

    b.iter(|| {
        gemm_avx512(&a, &b)
    });
}
```

---

## 🚀 Quick Start

### Day 1: Setup & Profiling

```bash
# Profile current implementation
cargo build --release
perf record -g cargo run --release --example inference_demo
perf report

# Or with flamegraph
cargo install flamegraph
cargo flamegraph --example inference_demo
```

### Day 2-3: SIMD Module Structure

```bash
# Create SIMD module
mkdir -p crates/rullur-cpu/src/simd
touch crates/rullur-cpu/src/simd/{mod.rs,avx512.rs,avx2.rs,neon.rs,fallback.rs}
```

### Day 4-7: AVX-512 GEMM Implementation

Focus on the critical path: matrix multiplication with AVX-512 intrinsics.

---

## 📚 References

### SIMD Resources

- **Intel Intrinsics Guide:** https://www.intel.com/content/www/us/en/docs/intrinsics-guide/
- **BLIS GEMM:** https://github.com/flame/blis
- **OpenBLAS:** https://github.com/xianyi/OpenBLAS
- **Rust SIMD:** https://doc.rust-lang.org/std/arch/

### Optimization Techniques

- Cache blocking
- Register tiling
- Prefetching
- Loop unrolling
- Instruction-level parallelism

---

**Next Steps:** Begin SIMD implementation starting with GEMM (highest impact)

**Status:** Analysis complete, ready for implementation
