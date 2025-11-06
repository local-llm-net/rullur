# Future Optimization Tasks

## High Priority

### 1. Blocked/Tiled GEMM for Fused Kernels (Phase 2.3 Follow-up)

**Context**: Fusion infrastructure is complete, but fused RmsNorm+GEMM kernel is 3-29x slower than unfused due to cache-unfriendly memory access patterns.

**Current Performance**:
- 1×512×512: 765 µs (unfused: 247 µs) → **0.32x speedup**
- 8×1024×1024: 72.5 ms (unfused: 2.46 ms) → **0.03x speedup**

**Target Performance**: 1.7x speedup (measured from literature)

**Root Cause**:
```rust
// Problem: Column-wise strided access in AVX2 kernel
for idx in 0..8 {
    w_vals[idx] = weight[[k + idx, out_col]];  // ~2KB stride, defeats cache
}
```

**Solution**: Implement block-tiled GEMM algorithm

**Approach**:
1. **Reference Implementations**:
   - Intel MKL SGEMM (proprietary, but well-documented)
   - OpenBLAS (open source): https://github.com/xianyi/OpenBLAS
   - BLIS (BSD license): https://github.com/flame/blis

2. **Key Techniques**:
   ```
   Block sizes tuned to cache hierarchy:
   - L1: 32KB per core → Use 64×64 f32 blocks (16KB)
   - L2: 256KB per core → Use 256×256 blocks
   - L3: Shared → Minimize traffic

   Algorithm:
   for (jj = 0; jj < N; jj += NC)      // L3 blocking
       pack B[jj:jj+NC, :] → B_packed
       for (ii = 0; ii < M; ii += MC)  // L2 blocking
           pack A[ii:ii+MC, :] → A_packed
           for (j = jj; j < jj+NC; j += NR)  // Register blocking
               for (i = ii; i < ii+MC; i += MR)
                   micro_kernel(A_packed, B_packed, C[i:i+MR, j:j+NR])
   ```

3. **Implementation Steps**:
   - [ ] Implement packing routines (row→column major conversion)
   - [ ] Implement micro-kernel (4×16 or 6×16 AVX2 blocks)
   - [ ] Add L1/L2/L3 blocking levels
   - [ ] Tune block sizes via benchmarking
   - [ ] Integrate into fused RmsNorm+GEMM

4. **Expected Results**:
   - Achieve 1.7x speedup for fused RmsNorm+GEMM
   - General GEMM performance competitive with OpenBLAS (80-90% of peak FLOPS)
   - Enable profitable fusion for other patterns (GEMM+GEMM, etc.)

**Estimated Effort**: 2-3 weeks
- Week 1: Study BLIS, implement packing + micro-kernel
- Week 2: Add blocking, tune parameters
- Week 3: Integration, benchmarking, validation

**References**:
- [1] "Anatomy of High-Performance GEMM" - Goto & Van de Geijn (2008)
- [2] "BLIS: A Framework for Generating GEMM-like Algorithms" - Van Zee & Van de Geijn (2015)
- [3] Intel MKL Developer Reference: https://software.intel.com/en-us/mkl-developer-reference-c

**Related Files**:
- `crates/rullur-cpu/src/fusion/rmsnorm_gemm.rs` - Current implementation
- `crates/rullur-cpu/benches/fusion_benchmarks.rs` - Benchmarks
- `FUSION_STATUS.md` - Detailed performance analysis

---

## Medium Priority

### 2. INT8 Quantized Fusion Kernels

**Goal**: Extend fusion to quantized operations
- Fused INT8 RmsNorm+GEMM
- Fused dequantize+GEMM
- Target: 2-3x speedup over separate kernels on CPU

**Blockers**: Requires #1 (proper GEMM tiling) first

---

### 3. FlashAttention-3 Integration

**Goal**: Upgrade from FlashAttention-2 to FlashAttention-3
- Async copy/compute overlap
- Warp-specialization for Hopper GPUs
- FP8 support

**References**: https://arxiv.org/abs/2407.08608

---

### 4. Ring Attention for Long Context

**Goal**: Support 1M+ token contexts
- Ring-style distributed attention
- Sequence parallelism across GPUs
- Integration with Rullur's multi-GPU backend

**Target**: LLaMA-3.1 70B with 1M context

---

## Low Priority

### 5. CUDA Graph Optimization

**Goal**: Reduce kernel launch overhead
- Build CUDA graphs for inference loops
- ~10-20% latency reduction for small batches

### 6. Custom Allocators for Specific Patterns

**Goal**: Optimize for common allocation patterns
- Arena allocator for temporary tensors
- Slab allocator for fixed-size KV cache blocks
- Pool allocator for weight tensors

---

## Completed Optimizations

✅ **Explicit Micro-Op Decomposition** (Phase 1)
✅ **Benchmarking Infrastructure** (Phase 2.1)
✅ **Graph Compiler with 5 Optimization Passes** (Phase 2.2)
✅ **Fusion Detection and Application Infrastructure** (Phase 2.3)

---

**Last Updated**: 2025-01-06
**Next Review**: After Phase 2.4 (Memory Management)
