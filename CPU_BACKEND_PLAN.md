# CPU Backend Development Plan

## Rationale

Develop and validate the entire Rullur architecture on CPU before GPU implementation:
- ✅ Hardware-agnostic design validation
- ✅ Faster development cycle (no GPU driver issues)
- ✅ Easier debugging with standard tools
- ✅ Numerical correctness validation
- ✅ Works on any development machine

## CPU Backend Architecture

### Implementation Strategy

```rust
// crates/rullur-cpu/src/lib.rs

pub struct CpuBackend {
    num_threads: usize,
    blas_handle: BlasHandle,
    allocator: CpuAllocator,
}

impl Backend for CpuBackend {
    fn execute_micro_op(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        match &op.op_type {
            MicroOpType::Gemm { .. } => self.execute_gemm(op, buffers),
            MicroOpType::FlashAttention { .. } => self.execute_attention(op, buffers),
            MicroOpType::RmsNorm { .. } => self.execute_rms_norm(op, buffers),
            // ... other ops
        }
    }
}
```

### Dependencies

**Linear Algebra:**
- `ndarray` - Rust array library
- `ndarray-linalg` - BLAS/LAPACK bindings
- OpenBLAS or Intel MKL (system libraries)

**Parallelization:**
- `rayon` - Data parallelism (already in deps)
- Multi-threaded execution across cores

**Memory:**
- Standard heap allocation
- No special GPU memory management needed

## Week-by-Week Plan

### Week 2: CPU Backend Foundation
**Days 1-2: Setup**
- [ ] Create `crates/rullur-cpu` crate
- [ ] Add BLAS dependencies
- [ ] Implement `CpuBackend` struct
- [ ] Basic memory allocator

**Days 3-5: Core Operations**
- [ ] GEMM using BLAS (sgemm/dgemm)
- [ ] RmsNorm implementation
- [ ] Basic attention (non-flash)
- [ ] Register ops in MicroOpLibrary

**Days 6-7: Testing & Benchmarking**
- [ ] Unit tests for each op
- [ ] Numerical correctness vs NumPy
- [ ] **Benchmark: Dispatch overhead <100ns**

### Week 3-4: Complete Operator Set
- [ ] RoPE implementation
- [ ] Swiglu activation
- [ ] Sampling operations (Top-P, Top-K)
- [ ] All remaining Llama ops

### Week 5: Integration
- [ ] Connect to decomposer
- [ ] Connect to executor
- [ ] End-to-end prefill test
- [ ] End-to-end decode test

### Week 6: Validation
- [ ] Load Llama-2-7B weights (CPU)
- [ ] Compare outputs vs HuggingFace
- [ ] Performance baseline on CPU
- [ ] **GO/NO-GO: Architecture validated**

## Performance Expectations

**CPU Backend (this machine):**
- Dispatch overhead: <100ns ✅ (same as GPU)
- Prefill: ~50-100 tokens/sec (acceptable for testing)
- Decode: ~5-10 tokens/sec (slow but validates correctness)
- Memory: Can handle 7B models in FP32 (~28GB)

**GPU Backend (later):**
- Prefill: 5000+ tokens/sec (100x faster)
- Decode: 100+ tokens/sec (20x faster)
- Memory: FP16/INT4 for larger models

## What This Validates

### Architecture ✅
- Micro-op abstraction works
- Dispatch mechanism correct
- Decomposition produces valid sequences
- Execution flow end-to-end

### Correctness ✅
- Numerical outputs match references
- Sampling produces valid tokens
- Memory management works
- API contracts correct

### What It Doesn't Validate ❌
- GPU performance
- Kernel optimization
- GPU memory pressure handling
- Multi-GPU parallelism

## Transition to GPU (Phase 1B)

**When GPU access available:**

1. **Implement `rullur-cuda` in parallel**
   - Same `Backend` trait
   - CUDA kernels for each op
   - Keep CPU backend for testing

2. **Performance comparison**
   - Same model, same inputs
   - CPU vs GPU throughput
   - Validate speedup (should be 50-100x)

3. **Gradual migration**
   - Develop on CPU
   - Test on CPU
   - Validate on GPU
   - Optimize on GPU

## Testing on This Machine

### Current Hardware Utilization

```bash
# CPU: 16 cores available
# RAM: 62GB total, 41GB free
# Can comfortably run:
- Llama-2-7B in FP32 (~28GB model + 10GB KV cache)
- Multiple concurrent requests for testing
- Full development environment
```

### What to Build Now

**Week 2 (Immediate):**
1. ✅ CPU backend crate
2. ✅ BLAS integration
3. ✅ Dispatch benchmarking
4. ✅ Core ops (GEMM, RmsNorm, RoPE)

**Week 3-4:**
1. ✅ Complete operator set
2. ✅ Numerical validation tests
3. ✅ Integration with decomposer

**Week 5-6:**
1. ✅ End-to-end inference
2. ✅ Performance baseline
3. ✅ Architecture validation

## Benefits of This Approach

### Development Speed ⚡
- No GPU driver issues
- Faster compile times
- Standard debugging tools
- Works on any machine

### Correctness First ✅
- Validate logic before optimization
- Easier to debug numerical issues
- Reference implementation for GPU

### Parallel Development 🚀
- CPU backend continues as test platform
- GPU backend developed independently
- Both implement same trait

### Production Ready 🎯
- CPU fallback for deployment
- Testing without GPU infrastructure
- Cloud deployments on CPU instances

## Success Criteria

**Week 6 Checkpoint:**
- [ ] CPU backend implements all Llama ops
- [ ] Dispatch overhead <100ns (measured)
- [ ] End-to-end inference working
- [ ] Outputs match HuggingFace (max error <1e-3)
- [ ] Performance baseline established

**GPU Transition (later):**
- [ ] CUDA backend implements same ops
- [ ] 50-100x speedup vs CPU
- [ ] Numerical parity with CPU backend

---

## Commands to Run

### Setup CPU Backend
```bash
# Install OpenBLAS (if not present)
sudo apt-get install libopenblas-dev

# Create CPU backend crate
cargo new --lib crates/rullur-cpu

# Add to workspace
# (edit Cargo.toml)
```

### Run Tests
```bash
# CPU backend tests
cargo test --package rullur-cpu

# Benchmark dispatch
cargo bench --package rullur-micro-ops --bench dispatch

# Full integration
cargo test --workspace
```

### Run Inference (when ready)
```bash
# CPU inference with Llama-2-7B
cargo run --release --bin rullur-server -- \
  --model llama-2-7b \
  --backend cpu \
  --num-threads 16
```

---

This approach lets us build and validate the entire architecture **right now** on this machine, then seamlessly transition to GPU when available!
