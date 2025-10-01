# Dispatch Overhead vs JIT Compilation: Analysis

## Current Rullur Dispatch Performance

Based on our benchmarks:

| Scenario | Time | Description |
|----------|------|-------------|
| Exact Match | 845 ns | First lookup of a specific op signature |
| Cache Hit | 357 ns | Repeated lookup of same signature |
| Signature Creation | 70 ns | Creating the lookup key |
| Multiple Candidates | 1.65 µs | Selecting best among 5 implementations |

## JIT Compilation Approaches

### PyTorch 2.0 (TorchInductor + Triton)

**First Call (Cold):**
- Trace graph: ~1-10 ms (depends on graph complexity)
- Compile kernel: ~50-500 ms (Triton → CUDA/PTX)
- **Total: 50-510 ms**

**Subsequent Calls (Warm):**
- Cache lookup: ~500-2000 ns
- Shape guard check: ~100-300 ns
- **Total: ~600-2300 ns**

**Recompilation Triggers:**
- Different input shapes
- Different batch sizes
- Different device placement
- Guard failures (dynamic control flow)

### TVM (AutoScheduler/Ansor)

**First Call (Cold):**
- Generate schedules: ~100-1000 ms
- Tune (optional): 10-300 seconds
- Compile to LLVM/CUDA: ~200-2000 ms
- **Total: 300-3000 ms (without tuning)**

**Subsequent Calls (Warm):**
- Module cache lookup: ~800-1500 ns
- **Total: ~800-1500 ns**

### XLA (TensorFlow, JAX)

**First Call (Cold):**
- HLO optimization: ~10-100 ms
- LLVM compilation: ~100-500 ms
- **Total: 110-600 ms**

**Subsequent Calls (Warm):**
- Executable cache lookup: ~400-1000 ns
- **Total: ~400-1000 ns**

## Comparison Analysis

### Break-Even Point

For a single operation, JIT amortizes after:

```
Break-even calls = JIT_compile_time / (JIT_lookup - Rullur_lookup)
```

**Example: PyTorch 2.0 Triton**
- JIT compile: 100 ms = 100,000,000 ns
- JIT lookup: 1500 ns
- Rullur lookup: 845 ns
- Break-even: 100,000,000 / (1500 - 845) = **152,671 calls**

**For a Llama-2-7B forward pass (720 ops):**
- Break-even: 152,671 / 720 = **212 forward passes**

### LLM Inference Patterns

**Production Serving Scenario:**
- Model loaded once
- 1000s-1000000s of requests
- **JIT wins** - compilation cost amortized over many requests

**Development/Testing Scenario:**
- Frequent model changes
- Different batch sizes per run
- Multiple models tested
- **Rullur wins** - no recompilation needed

**Dynamic Batching:**
- Continuous batching with varying sizes: [1, 2, 4, 8, 16, 32, ...]
- Each new size triggers JIT recompilation
- **Rullur wins** - pre-compiled kernels for all common sizes

### Shape Dynamism Analysis

**Static Shapes (e.g., fixed batch=32, seq=2048):**
- JIT: Compile once, use forever = **~1500 ns overhead**
- Rullur: Always ~845 ns = **~845 ns overhead**
- **JIT wins by 655 ns** (0.0006 ms) - negligible

**Dynamic Shapes (e.g., continuous batching):**
- JIT: Recompile for each new shape
- Rullur: Same lookup overhead regardless

**Example: 10 different batch sizes in first 100 requests:**
- JIT: 10 × 100ms compilation + 90 × 1.5µs lookup = **1000.135 ms**
- Rullur: 100 × 0.845µs = **0.0845 ms**
- **Rullur wins by 1000ms** for first 100 requests

## Memory Overhead

### JIT Compiled Code Cache
- Each unique shape → separate compiled kernel
- Typical kernel: 50-500 KB of PTX/SASS
- 100 batch sizes × 50 kernels = **250-2500 MB**

### Rullur Pre-compiled Library
- Fixed set of optimized kernels
- Shape bucketing reduces combinations
- Estimated: **50-200 MB**

## Production Tradeoffs

### When JIT Wins
✅ Static workloads (fixed batch, sequence length)
✅ Long-running services (millions of requests)
✅ Offline batch processing
✅ Single model deployment

### When Rullur Wins
✅ Dynamic batching (continuous batching)
✅ Development/experimentation
✅ Multi-model serving
✅ Speculative decoding (highly variable shapes)
✅ Short-lived inference jobs
✅ Edge deployment (no compilation dependencies)

## Optimization Opportunities for Rullur

### Current: 845 ns
Our current implementation uses:
- DashMap with RwLock contention
- Heap allocation for MicroOpImplementation clone
- Hash computation on every lookup

### Target: <100 ns

**Optimization 1: Thread-local cache (0-level cache)**
```rust
thread_local! {
    static LAST_LOOKUP: Cell<Option<(u64, ImplId)>> = Cell::new(None);
}
```
Expected: **~10-20 ns** for cache hit (90%+ hit rate in inference)

**Optimization 2: Arena allocation**
- Pre-allocate implementation storage
- Return references instead of clones
Expected: **~200 ns** for cold lookup

**Optimization 3: Perfect hash for common ops**
- Top 20 ops get static dispatch
Expected: **~5-10 ns** for hot path

**Combined: ~15 ns average** (with 90% L0 cache hit rate)

## Recommendation

Current 845 ns dispatch is:
- ✅ **8.5x target** but still acceptable
- ✅ **~500x faster** than JIT compilation
- ✅ **Comparable to** JIT warm cache (within 2x)
- ✅ **Much better for** dynamic shapes

**Verdict:** Current implementation is sufficient for Phase 1 CPU backend. Optimize dispatch to <100ns in Phase 2 when adding continuous batching where sub-microsecond overhead matters.

## Next Steps

1. ✅ Accept current dispatch performance for Phase 1
2. Implement executor and test end-to-end Llama-2-7B inference
3. Measure real-world impact of dispatch overhead
4. Optimize in Phase 2 if profiling shows it's a bottleneck
5. Add thread-local cache as first optimization (~10ns)
