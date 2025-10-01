# Rullur Phase 2: Performance & Advanced Features

**Start Date:** 2025-10-01
**Duration:** 8 weeks
**Status:** Planning → Implementation

---

## 🎯 Phase 2 Goals

Enhance Rullur with critical performance optimizations and advanced features:

1. **SIMD Optimizations** - 2-4x CPU speedup
2. **Kernel Fusion** - 10-20% latency reduction
3. **Speculative Decoding** - 2-3x faster generation
4. **LoRA Adapters** - Fine-tuned model support
5. **Streaming Inference** - Progressive token generation

---

## 📅 Implementation Timeline

### **Weeks 1-2: SIMD Optimizations** (Days 1-14)

**Goal:** 2-4x CPU performance improvement through vectorization

#### Week 1: Foundation & Hot Path Analysis
- **Day 1-2:** Profile current CPU backend, identify bottlenecks
  - Run perf/flamegraph analysis
  - Identify top 5 hot functions
  - Measure baseline performance metrics

- **Day 3-4:** Design SIMD abstraction layer
  - Create `simd_ops.rs` module
  - Define SIMD trait interface
  - Platform detection (AVX2, AVX-512, NEON)

- **Day 5-7:** Implement AVX-512 GEMM kernel
  - Vectorized matrix multiplication
  - Cache-friendly tiling
  - Benchmark vs naive implementation

**Deliverables:**
- [ ] Performance profiling report
- [ ] SIMD abstraction layer
- [ ] AVX-512 GEMM kernel (2-3x faster)

#### Week 2: Quantized Operations & Optimization
- **Day 8-10:** SIMD-optimized quantized GEMM
  - INT8 vectorized operations
  - INT4 packed SIMD operations
  - Mixed-precision optimizations

- **Day 11-12:** Vectorize other hot operations
  - RMSNorm with SIMD
  - RoPE with SIMD
  - SwiGLU with SIMD

- **Day 13-14:** Integration & benchmarking
  - End-to-end performance testing
  - Compare vs baseline
  - Document improvements

**Deliverables:**
- [ ] SIMD quantized operations
- [ ] Comprehensive benchmarks
- [ ] 2-4x speedup achieved

**Expected Performance:**
```
Operation           Baseline    SIMD       Speedup
GEMM (F32)         45 ms       15 ms       3.0x
GEMM (INT8)        12 ms       4 ms        3.0x
RMSNorm            2.3 ms      0.8 ms      2.9x
Overall latency    50 ms       18 ms       2.8x
```

---

### **Week 3: Kernel Fusion** (Days 15-21)

**Goal:** 10-20% latency reduction through operation fusion

#### Implementation Plan

**Day 15-16:** Design fusion framework
- Identify fusion opportunities
- Design fused operation API
- Create fusion planner

**Day 17-18:** Implement key fusions
- RMSNorm + GEMM fusion
- GEMM + ReLU fusion
- Add + LayerNorm fusion

**Day 19-20:** Attention-specific fusions
- QKV projection fusion
- Softmax + dropout fusion
- Attention output fusion

**Day 21:** Testing & benchmarks
- Verify numerical correctness
- Measure latency improvements
- Integration testing

**Deliverables:**
- [ ] Fusion framework
- [ ] 3-5 critical fusions implemented
- [ ] 10-20% latency reduction

**Fused Operations:**
```rust
// Before: 2 kernel launches
let x = rmsnorm(input);
let output = gemm(x, weight);

// After: 1 fused kernel
let output = rmsnorm_gemm_fused(input, weight);
// Saves kernel launch overhead + memory bandwidth
```

---

### **Weeks 4-5: Speculative Decoding** (Days 22-35)

**Goal:** 2-3x faster generation through speculation

#### Week 4: Core Implementation

**Day 22-24:** Architecture design
- Draft model selection strategy
- Verification logic design
- Speculation tree structure

**Day 25-27:** Draft model implementation
- Small model loading
- Parallel speculation (generate N tokens)
- Token tree management

**Day 28:** Integration foundation
- Modify generation loop
- Add speculation hooks
- Basic verification

**Deliverables:**
- [ ] Speculative decoding design doc
- [ ] Draft model support
- [ ] Basic speculation working

#### Week 5: Optimization & Tuning

**Day 29-31:** Verification & acceptance
- Efficient verification (batch verify)
- Adaptive speculation depth
- Acceptance rate tracking

**Day 32-33:** Performance tuning
- Optimize draft model size
- Tune speculation parameters
- Benchmark improvements

**Day 34-35:** Testing & examples
- Comprehensive testing
- Example: speculative_generation.rs
- Documentation

**Deliverables:**
- [ ] Complete speculative decoding
- [ ] 2-3x generation speedup
- [ ] Adaptive tuning

**Expected Results:**
```
Metric              Without     With Spec   Improvement
Tokens/sec          45          120         2.7x
Latency/token       22 ms       8.3 ms      2.6x
Acceptance rate     N/A         65%         -
```

---

### **Week 6: LoRA Adapters** (Days 36-42)

**Goal:** Support fine-tuned LoRA models

#### Implementation Plan

**Day 36-37:** LoRA architecture
- Design adapter structure
- Weight merging strategy
- Multi-adapter management

**Day 38-39:** Weight loading
- SafeTensors LoRA format
- Adapter weight parsing
- Weight dimension validation

**Day 40-41:** Fused inference
- LoRA + base weight fusion
- Efficient adapter application
- Memory-efficient implementation

**Day 42:** Testing & examples
- Unit tests for adapters
- Example: lora_inference.rs
- Documentation

**Deliverables:**
- [ ] LoRA adapter system
- [ ] Weight loading & merging
- [ ] Multi-adapter support
- [ ] Example & tests

**LoRA Structure:**
```rust
pub struct LoraAdapter {
    name: String,
    rank: usize,
    alpha: f32,
    target_modules: Vec<String>,
    weights: HashMap<String, LoraWeight>,
}

pub struct LoraWeight {
    lora_a: Tensor,  // [rank, in_features]
    lora_b: Tensor,  // [out_features, rank]
}

// Efficient fused application:
// output = x @ (W + (B @ A) * (alpha / rank))
```

---

### **Week 7: Streaming Inference** (Days 43-49)

**Goal:** Progressive token generation with backpressure

#### Implementation Plan

**Day 43-44:** Streaming API design
- Token stream abstraction
- Async/channel-based design
- Backpressure handling

**Day 45-46:** Core implementation
- Token-by-token generation
- Stream state management
- Cancellation support

**Day 47-48:** Integration features
- Server-sent events (SSE)
- WebSocket support
- Rate limiting

**Day 49:** Testing & examples
- Streaming tests
- Example: streaming_server.rs
- Documentation

**Deliverables:**
- [ ] Streaming inference API
- [ ] Token stream implementation
- [ ] SSE/WebSocket support
- [ ] Example server

**API Design:**
```rust
pub struct TokenStream {
    receiver: Receiver<GenerationToken>,
    generation_handle: JoinHandle<()>,
}

pub enum GenerationToken {
    Token { id: u32, text: String, logprob: f32 },
    Done { stats: GenerationStats },
    Error { message: String },
}

// Usage:
let stream = model.generate_stream(prompt, config)?;
for token in stream {
    match token {
        Token { text, .. } => print!("{}", text),
        Done { stats } => println!("\n{:?}", stats),
        Error { msg } => eprintln!("Error: {}", msg),
    }
}
```

---

### **Week 8: Integration & Polish** (Days 50-56)

**Goal:** Integrate all features, optimize, and document

#### Tasks

**Day 50-51:** Integration testing
- Test all features together
- Identify interactions/conflicts
- Performance regression testing

**Day 52-53:** Optimization pass
- Profile integrated system
- Optimize hot paths
- Memory usage tuning

**Day 54-55:** Documentation & examples
- Update all documentation
- Create comprehensive examples
- Write migration guides

**Day 56:** Final benchmarks & release prep
- Run full benchmark suite
- Prepare release notes
- Version bump to 0.2.0

**Deliverables:**
- [ ] All features integrated
- [ ] Comprehensive examples
- [ ] Performance report
- [ ] Release ready

---

## 📊 Success Metrics

### Performance Targets

| Metric | Baseline | Target | Stretch Goal |
|--------|----------|--------|--------------|
| CPU latency | 50 ms/token | 18 ms/token (2.8x) | 12 ms/token (4x) |
| With speculation | N/A | 8 ms/token (6x) | 5 ms/token (10x) |
| Memory usage | 2x model | 1.5x model | 1.2x model |
| Throughput (batch) | 16x | 20x | 25x |

### Feature Completeness

- [ ] SIMD: AVX-512, AVX2, NEON support
- [ ] Fusion: 5+ critical operations fused
- [ ] Speculation: Adaptive depth, 60%+ acceptance
- [ ] LoRA: Multi-adapter, efficient merging
- [ ] Streaming: SSE, WebSocket, backpressure

### Quality Metrics

- [ ] All tests passing (target: 150+ tests)
- [ ] No performance regressions
- [ ] Documentation for all new features
- [ ] 3+ examples per feature
- [ ] Code coverage >85%

---

## 🏗️ Technical Architecture

### Module Structure

```
rullur/
├── crates/
│   ├── rullur-cpu/
│   │   ├── simd/                  # NEW: SIMD operations
│   │   │   ├── mod.rs
│   │   │   ├── avx512.rs
│   │   │   ├── avx2.rs
│   │   │   ├── neon.rs
│   │   │   └── fallback.rs
│   │   ├── fused_ops/             # NEW: Fused kernels
│   │   │   ├── rmsnorm_gemm.rs
│   │   │   ├── attention_fused.rs
│   │   │   └── mod.rs
│   │   └── ...
│   ├── rullur-executor/
│   │   ├── speculative/           # NEW: Speculative decoding
│   │   │   ├── draft_model.rs
│   │   │   ├── verification.rs
│   │   │   ├── speculation_tree.rs
│   │   │   └── mod.rs
│   │   ├── streaming/             # NEW: Streaming inference
│   │   │   ├── token_stream.rs
│   │   │   ├── sse_handler.rs
│   │   │   └── mod.rs
│   │   └── ...
│   ├── rullur-model-loader/
│   │   ├── lora/                  # NEW: LoRA adapters
│   │   │   ├── adapter.rs
│   │   │   ├── weight_merging.rs
│   │   │   ├── loader.rs
│   │   │   └── mod.rs
│   │   └── ...
└── examples/
    ├── simd_benchmark.rs          # NEW
    ├── speculative_generation.rs  # NEW
    ├── lora_inference.rs          # NEW
    ├── streaming_server.rs        # NEW
    └── fused_operations.rs        # NEW
```

---

## 🔧 Implementation Details

### SIMD Operations

**Platform Detection:**
```rust
#[cfg(target_arch = "x86_64")]
pub fn detect_simd_level() -> SimdLevel {
    if is_x86_feature_detected!("avx512f") {
        SimdLevel::Avx512
    } else if is_x86_feature_detected!("avx2") {
        SimdLevel::Avx2
    } else {
        SimdLevel::Fallback
    }
}
```

**SIMD GEMM (AVX-512):**
```rust
#[target_feature(enable = "avx512f")]
unsafe fn gemm_avx512(
    a: &[f32],
    b: &[f32],
    c: &mut [f32],
    m: usize,
    n: usize,
    k: usize,
) {
    // Use 16-wide float vectors (512 bits)
    // Implement tiled matrix multiplication
    // Optimize for cache locality
}
```

### Kernel Fusion

**Fused RMSNorm + GEMM:**
```rust
pub fn rmsnorm_gemm_fused(
    input: &Tensor,
    weight: &Tensor,
    gemm_weight: &Tensor,
    eps: f32,
) -> Result<Tensor> {
    // Single pass: normalize and multiply
    // Saves memory bandwidth and kernel launch overhead
    // ~15% faster than separate operations
}
```

### Speculative Decoding

**Speculation Tree:**
```rust
pub struct SpeculationTree {
    root: TokenId,
    branches: Vec<SpeculativeBranch>,
    max_depth: usize,
}

impl SpeculationTree {
    pub fn generate(&mut self, draft_model: &DraftModel) -> Vec<TokenId> {
        // Generate N speculative tokens using draft model
    }

    pub fn verify(&mut self, target_model: &Model) -> Vec<TokenId> {
        // Verify with target model in parallel
        // Return accepted tokens
    }
}
```

### LoRA Adapters

**Weight Merging:**
```rust
pub fn merge_lora_weights(
    base_weight: &Tensor,
    lora_a: &Tensor,
    lora_b: &Tensor,
    alpha: f32,
    rank: usize,
) -> Tensor {
    // Efficient merging: W' = W + (B @ A) * (alpha / rank)
    // Can be done at load time or runtime
}
```

### Streaming

**Token Stream:**
```rust
pub async fn generate_stream(
    &self,
    prompt: &str,
    config: GenerationConfig,
) -> Result<TokenStream> {
    let (tx, rx) = channel(64);

    tokio::spawn(async move {
        for token in generation_loop(prompt, config) {
            if tx.send(token).await.is_err() {
                break; // Client disconnected
            }
        }
    });

    Ok(TokenStream { receiver: rx })
}
```

---

## 📈 Benchmarking Plan

### Benchmarks to Track

1. **SIMD Performance**
   - GEMM throughput (GFLOPS)
   - Quantized GEMM speedup
   - Memory bandwidth utilization

2. **Kernel Fusion**
   - Latency reduction per fused op
   - Memory bandwidth savings
   - Cache hit rates

3. **Speculative Decoding**
   - Tokens/second improvement
   - Acceptance rate
   - Draft model overhead

4. **LoRA**
   - Adapter loading time
   - Inference overhead
   - Memory usage

5. **Streaming**
   - Time to first token
   - Streaming throughput
   - Backpressure handling

### Benchmark Suite

```bash
# Run all Phase 2 benchmarks
cargo bench --features phase2

# Individual benchmarks
cargo bench simd_gemm
cargo bench fused_operations
cargo bench speculative_decoding
cargo bench lora_inference
cargo bench streaming_performance
```

---

## 🧪 Testing Strategy

### Unit Tests
- [ ] SIMD correctness (vs naive)
- [ ] Fusion numerical accuracy
- [ ] Speculation verification logic
- [ ] LoRA weight merging
- [ ] Streaming cancellation

### Integration Tests
- [ ] End-to-end with SIMD
- [ ] Full speculation pipeline
- [ ] Multi-adapter switching
- [ ] Streaming with backpressure

### Performance Tests
- [ ] No regressions on baseline
- [ ] All optimizations effective
- [ ] Memory usage within bounds

---

## 📚 Documentation Plan

### Technical Documentation
- [ ] SIMD.md - SIMD optimization guide
- [ ] KERNEL_FUSION.md - Fusion techniques
- [ ] SPECULATIVE_DECODING.md - Architecture & tuning
- [ ] LORA_ADAPTERS.md - Adapter usage guide
- [ ] STREAMING_API.md - Streaming reference

### Examples
- [ ] examples/simd_benchmark.rs
- [ ] examples/speculative_generation.rs
- [ ] examples/lora_inference.rs
- [ ] examples/streaming_server.rs
- [ ] examples/all_features_demo.rs

### Migration Guides
- [ ] Migrating to SIMD-optimized ops
- [ ] Enabling speculative decoding
- [ ] Using LoRA adapters
- [ ] Streaming integration

---

## 🎯 Phase 2 Completion Criteria

### Must Have ✅
- [ ] 2x+ CPU speedup from SIMD
- [ ] 3+ fused operations working
- [ ] Speculative decoding functional
- [ ] LoRA loading & inference
- [ ] Basic streaming working
- [ ] All tests passing
- [ ] Documentation complete

### Nice to Have 🎁
- [ ] 4x CPU speedup (stretch)
- [ ] Adaptive speculation tuning
- [ ] Hot-swapping LoRA adapters
- [ ] WebSocket streaming
- [ ] Mobile NEON optimizations

---

## 🚀 Getting Started

### Week 1, Day 1 - Right Now!

Let's start with **SIMD optimizations** as they're foundational:

1. Profile the current CPU backend
2. Identify hot paths
3. Design SIMD abstraction layer
4. Begin AVX-512 GEMM implementation

**Ready to start?** 🏃‍♂️

---

**Last Updated:** 2025-10-01
**Phase Status:** Starting
**Next Review:** After Week 2 (SIMD complete)
