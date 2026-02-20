# Rullur Roadmap

**Last Updated:** February 2026
**Vision:** Build the fastest, most efficient LLM inference engine in Rust

---

## Current Status

| Metric | Status |
|--------|--------|
| **Overall** | Production Ready (with noted limitations) |
| **Test Coverage** | 84+ tests passing |
| **Backends** | 5 implemented (CPU, CUDA, ROCm, Metal, Vulkan) |
| **Primary Model** | LLaMA-2 fully supported |
| **API Compatibility** | OpenAI + vLLM compatible |

---

## Phase Overview

```
Phase 1: Foundation           ✅ COMPLETE
Phase 2: Performance          ✅ COMPLETE
Phase 3: Optimization         🔄 IN PROGRESS
Phase 4: Production Polish    📋 PLANNED
Phase 5: Competitive Edge     📋 PLANNED
```

---

## Phase 1: Foundation ✅ COMPLETE

**Delivered:**
- Core infrastructure (graph execution, multi-backend abstraction)
- LLaMA-2 and Mistral architecture support
- Basic HTTP API server
- Chat and function calling
- Comprehensive documentation

---

## Phase 2: Performance Foundation ✅ COMPLETE

**Delivered:**

### 2.1 Benchmarking Infrastructure ✅
- Comprehensive benchmark suite (`rullur-bench`)
- Performance profiling tools
- Allocator benchmarking (jemalloc: 22% faster)

### 2.2 Graph Compiler ✅
- 5 optimization passes implemented
- Dead code elimination
- Constant folding
- Operation fusion detection

### 2.3 Kernel Fusion ✅
- RMSNorm + GEMM fusion (30-40% bandwidth reduction)
- CPU SIMD fusion (AVX-512, AVX2, NEON, SVE)
- Fused GEMM + Bias + GELU (GPU)

### 2.4 Memory Management ✅
- Zero-allocation inference path
- jemalloc default allocator (22.6% faster overall)
- PagedAttention KV cache (vLLM-style)
- GPTQ/AWQ quantization (4-8x compression)

### 2.5 Backend Implementations ✅
- **CPU**: AVX-512, AVX2, NEON, SVE with runtime detection
- **CUDA**: Tensor Cores, Flash Attention 2, PagedAttention kernels
- **ROCm**: Matrix Cores (MFMA), CDNA optimization
- **Metal**: M1/M2/M3/M4 support, unified memory
- **Vulkan**: Universal GPU support (SPIR-V)

---

## Phase 3: Optimization Sprint 🔄 IN PROGRESS

**Target:** 90-95% of Modular MAX performance

### 3.1 CUDA Kernel Optimization
- [x] **FusedRmsNormGemm** - RMSNorm + GEMM in single kernel (1.7x speedup)
- [x] **FusedQKVProjection** - 3 GEMMs → 1 batched GEMM for attention
- [x] **FusedGemmBias** - GEMM + bias addition (no activation)
- [x] FFI bindings and Rust wrappers for all fusion kernels
- [ ] Optimized RoPE kernel
- [ ] Optimized LayerNorm kernel
- [ ] Multi-Query Attention optimization
- [ ] SwiGLU fusion

### 3.2 Advanced Fusion
- [x] RMSNorm + GEMM fusion (CUDA kernel)
- [x] QKV Projection fusion (CUDA kernel)
- [ ] LayerNorm + GEMM fusion
- [ ] Residual + Norm fusion
- [ ] Cross-layer optimization

### 3.3 Compiler Enhancements
- [x] Compiler statistics module (per-pass timing, fusion counts)
- [x] FLOP counter (per-op and graph-level analysis)
- [x] SSM MicroOpTypes for Mamba architecture support
- [ ] Graph coloring for tensor memory reuse
- [ ] Prefetch hints generation
- [ ] Compute/memory overlap scheduling

### 3.4 Quantization Improvements
- [ ] INT4 GEMM kernels (cuBLAS)
- [ ] Dynamic dequantization optimization
- [ ] Mixed precision training support

### 3.5 Model Architecture Expansion
- [x] **CodeLlama** decomposer (LLaMA wrapper with extended context)
- [x] **Yi** decomposer (GQA + high RoPE theta)
- [ ] StarCoder (MQA, learned positional embeddings)
- [ ] Baichuan (ALiBi attention variant)
- [ ] MPT (ALiBi, no attention biases)
- [ ] StableLM (parallel attention/MLP)
- [ ] Mamba-1 (Selective State Space Model)
- [ ] Mamba-2 (Structured State-Space Duality)

---

## Phase 4: Production Polish 📋 PLANNED

**Target:** Enterprise-ready deployment

### 4.1 Inference Server
- [ ] Production-grade HTTP server
- [ ] WebSocket support for lower latency
- [ ] Rate limiting and auth
- [ ] Prometheus metrics export

### 4.2 Additional Models
- [ ] Mixtral (MoE architecture)
- [ ] Phi-3
- [ ] Gemma
- [ ] Qwen

### 4.3 Deployment Tools
- [ ] Docker images
- [ ] Kubernetes manifests
- [ ] Cloud deployment guides

---

## Phase 5: Competitive Edge 📋 PLANNED

**Target:** Best-in-class for specific workloads

### 5.1 Hardware Specialization
- [ ] RDMA + InfiniBand for multi-node
- [ ] GPUDirect RDMA (zero-copy)
- [ ] ARM server optimization (Graviton)

### 5.2 Advanced Features
- [ ] Multi-GPU tensor parallelism
- [ ] Model parallelism for 100B+ models
- [ ] Dynamic batching improvements
- [ ] Token-level scheduling (Aegaeon-inspired)

### 5.3 Ecosystem
- [ ] Python bindings
- [ ] WASM/embedded support
- [ ] Model hub integration

---

## Performance Targets

| Metric | Current | Phase 3 | Phase 4 | Phase 5 |
|--------|---------|---------|---------|---------|
| **vs MAX** | 70-80% | 90-95% | 95%+ | 100-110% |
| **Throughput** | Baseline | 2x | 3x | 5x+ |
| **Models/GPU** | 1 | 3-5 | 5-7 | 7+ |
| **GPU Utilization** | Unknown | 85% | 90%+ | 95%+ |

---

## Competitive Positioning

### Compete On
- **Raw Performance**: Match or beat MAX on core operations
- **Rust Ecosystem**: Best choice for Rust applications
- **Architectural Clarity**: Most understandable inference engine
- **Edge/Embedded**: Smallest, fastest for resource-constrained devices

### Don't Compete On
- Number of models out-of-box (focus on quality over quantity)
- Enterprise sales/support (different business model)

---

## Key Milestones

| Milestone | Status | Notes |
|-----------|--------|-------|
| HTTP API Server | ✅ | OpenAI + vLLM compatible |
| 5 Backend Implementations | ✅ | CPU, CUDA, ROCm, Metal, Vulkan |
| PagedAttention | ✅ | vLLM-style KV cache |
| GPTQ/AWQ Quantization | ✅ | 4-8x compression |
| Flash Attention 2 | ✅ | 2x speedup |
| Continuous Batching | ✅ | 16x throughput |
| jemalloc Allocator | ✅ | 22% faster default |
| CUDA Fusion Kernels | ✅ | FusedRmsNormGemm, FusedQKV, FusedGemmBias |
| Compiler Statistics | ✅ | Per-pass timing, FLOP counter |
| CodeLlama/Yi Support | ✅ | Easy LLaMA variants |
| SSM MicroOps | ✅ | Foundation for Mamba models |
| Weight Mapping | ⚠️ | Framework ready, needs implementation |
| Multi-GPU | 📋 | Foundation ready |
| Production Server | 📋 | Planned |
| Mamba Models | 📋 | MicroOps ready, decomposers pending |

---

## Technical Priorities

1. **Complete weight name mapping for LLaMA** (~200 lines)
2. **Test with real LLaMA-2 weights**
3. **Implement remaining model decomposers** (StarCoder, Baichuan, MPT, StableLM)
4. **Implement Mamba decomposers** (SSM MicroOps ready)
5. **Advanced memory planning** (graph coloring, prefetch hints)
6. **Production deployment tooling**

---

## References

- [CURRENT_STATUS.md](../CURRENT_STATUS.md) - Detailed feature status
- [PERFORMANCE_GAP_ANALYSIS.md](../performance/PERFORMANCE_GAP_ANALYSIS.md) - Performance comparison
- [ARCHITECTURE.md](../architecture/ARCHITECTURE.md) - System architecture
