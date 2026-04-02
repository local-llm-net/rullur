# Rullur vs Modular MAX

A detailed comparison between Rullur and Modular MAX, the compiler-based enterprise inference platform.

---

## Overview

### Modular MAX

[Modular MAX](https://www.modular.com/) is a commercial inference platform built on MLIR-based graph compilation and the Mojo programming language. It automatically optimizes model execution through kernel fusion, hardware specialization, and graph-level transformations. MAX supports 500+ models, ships in containers under 700 MB (90% smaller than vLLM), and includes enterprise deployment features like the Mammoth scheduler for cluster-level utilization.

**Key stats**: Commercial license, Mojo/Python, 500+ models, 16% faster than vLLM on Qwen3-8B (their benchmarks), 6% faster than SGLang.

### Rullur

Rullur is an open-source Rust inference engine that decomposes models into explicit micro-ops and dispatches them to pre-compiled backend kernels. It prioritizes transparency and extensibility over automatic optimization, with five hardware backends and 32 model architectures.

**Key stats**: Apache 2.0, Rust, 32 models, ~8.9 tok/s on CPU (SmolLM2-135M). Not yet benchmarked on GPU.

---

## Architecture Philosophy

These two engines represent fundamentally different approaches to the same problem.

### MAX: Compile, optimize, run

MAX uses an MLIR-based graph compiler that ingests a model, applies optimization passes (constant folding, dead code elimination, kernel fusion, hardware specialization, memory layout optimization), and emits an optimized execution graph:

```
Model (PyTorch / ONNX / Mojo)
    |
    v
MAX Graph Compiler (MLIR-based)
    |-- Graph optimization passes
    |-- Automatic kernel fusion
    |-- Hardware specialization
    |-- Memory layout optimization
    v
Optimized execution graph
    |
    v
MAX Runtime (Mojo kernels)
    v
Hardware (CPU / GPU / Accelerator)
```

**Philosophy**: "Compile once, optimize aggressively, run anywhere."

The compiler makes optimization decisions that a human would find tedious or error-prone: fusing adjacent operations, selecting memory layouts for specific hardware, and specializing kernels for known tensor dimensions. The cost is a compilation step and less visibility into what the compiler decided.

### Rullur: Decompose, dispatch, execute

Rullur decomposes models into micro-ops and dispatches each one to a pre-compiled, backend-specific kernel:

```
Model definition
    |
    v
Architecture Decomposer (Rust)
    |-- Break into ~60 micro-op types
    |-- Build computation graph
    v
Micro-op graph
    |
    v
Backend Executor (Rust)
    |-- Match each micro-op to pre-compiled kernel
    |-- Dispatch with <100ns overhead
    v
Hardware (CPU / CUDA / ROCm / Metal / Vulkan)
```

**Philosophy**: "Explicit decomposition, pluggable backends, full visibility."

Every optimization in Rullur is visible in the code. If RMSNorm and GEMM are fused, it is because a developer wrote a fused kernel and wired it into the decomposer. There is no compiler making decisions behind the scenes.

---

## The Compiler vs Micro-Op Tradeoff

This is the central architectural difference and it has real consequences:

| Aspect | MAX (compiler) | Rullur (micro-ops) |
|--------|---------------|-------------------|
| **Optimization** | Automatic -- compiler discovers fusion opportunities | Manual -- developer writes fused kernels |
| **First-request latency** | Compilation overhead (mitigated by caching) | <100ns dispatch, zero compilation |
| **Optimization ceiling** | Higher (compiler can find non-obvious fusions) | Lower (limited to what developers implement) |
| **Transparency** | Lower (compiler is a black box) | Higher (every op is explicit) |
| **Debugging** | Harder (optimized graph differs from source) | Easier (execution matches source) |
| **Portability** | Automatic (compiler targets different hardware) | Manual (each backend implemented separately) |
| **Extensibility** | Write Mojo op, compiler fuses it automatically | Write Rust op per backend, wire manually |
| **Dynamic workloads** | Recompilation for new shapes (cached) | No recompilation needed |

Neither approach is strictly better. The compiler approach achieves higher peak throughput through automatic optimization. The micro-op approach provides better transparency and predictability. The right choice depends on whether you value performance or understanding.

---

## Performance

### Modular MAX

MAX publishes benchmarks showing competitive or superior performance:

| Metric | MAX | vs vLLM | vs SGLang |
|--------|-----|---------|-----------|
| Total completion (Qwen3-8B) | Fastest | 16% faster | 6% faster |
| Time to first token | Most consistent | 48% faster | -- |
| Throughput (tok/s) | 89.9 | 18% faster (75.9) | -- |
| Container size | <700 MB | 90% smaller | -- |

MAX's performance comes from automatic kernel fusion, hardware specialization, and the Mammoth scheduler for cluster utilization.

### Rullur

| Metric | Performance | Conditions |
|--------|-------------|------------|
| Token generation | ~8.9 tok/s | CPU, SmolLM2-135M |
| Micro-op dispatch | <100 ns | Pre-compiled kernels |
| Dynamic batch dispatch | 871 ns/op | 15-op mixed batch sizes |
| JIT comparison | 45,000x faster first call | vs PyTorch JIT on dynamic batching |

**Rullur has not been benchmarked against MAX on GPU.** The dispatch overhead numbers show Rullur's advantage in dynamic, cold-start scenarios, but end-to-end throughput on large models has not been measured.

### Honest assessment

MAX is faster for sustained throughput on large models. Its compiler finds optimizations that would require significant manual effort in Rullur. Rullur's advantage is in cold-start and dynamic-shape scenarios where compilation latency matters, but this is a narrow advantage compared to MAX's overall throughput lead.

---

## Extensibility

### MAX: Write once, fuse automatically

Adding a custom operation in MAX means writing a Mojo function that the compiler can reason about:

```python
@custom_op("my_op")
def my_custom_op(input: Tensor) -> Tensor:
    # Mojo code
    # Compiler automatically fuses with adjacent ops
    # Hardware-portable without changes
    return output
```

The compiler handles fusion, hardware specialization, and memory layout. You write the operation once and it works across supported hardware.

### Rullur: Implement per backend, wire explicitly

Adding a custom operation in Rullur means defining the op and implementing it for each backend:

```rust
// 1. Define the micro-op
pub enum MicroOpType {
    MyCustomOp { param: usize },
    // ...
}

// 2. Implement for CPU backend
impl CpuBackend {
    fn execute_my_custom_op(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        // CPU-specific implementation with SIMD
    }
}

// 3. Implement for CUDA backend
impl CudaBackend {
    fn execute_my_custom_op(&self, op: &MicroOp, buffers: &BufferMap) -> Result<()> {
        // CUDA kernel launch
    }
}

// 4. Repeat for Metal, ROCm, Vulkan...
```

This is more work, but you have complete control over each backend's implementation. There is no compiler to fight if you need non-standard behavior.

### Tradeoff

| Aspect | MAX | Rullur |
|--------|-----|--------|
| Effort to add new op | Low (one Mojo function) | Medium-high (one per backend) |
| Automatic fusion | Yes | No (manual fusion only) |
| Per-backend control | Limited (compiler decides) | Full |
| Type safety | Mojo's type system | Rust's ownership + type system |
| Hardware portability | Automatic | Manual |

---

## What MAX Does Better

**Performance.** MAX's compiler-driven optimization produces faster execution on large models. The automatic kernel fusion and hardware specialization are difficult to replicate manually.

**Model count.** 500+ models versus 32. MAX's graph compiler can ingest PyTorch and ONNX models, giving it much broader coverage.

**Deployment.** Enterprise-grade container images under 700 MB, Kubernetes support, the Mammoth scheduler for cluster utilization, and commercial support contracts.

**Hardware portability.** Write a model or custom op once and the compiler targets different hardware automatically. No per-backend implementation needed.

**Automatic optimization.** The MLIR compiler finds and applies optimizations (fusion, layout, specialization) that would require expert knowledge to implement manually.

**Production track record.** Customers like Inworld (60% cost reduction), Qwerky AI (50% faster GPU), and TensorWave report significant production benefits.

---

## What Rullur Does Better

**Transparency.** Every operation in Rullur is an explicit micro-op. There is no compiler making invisible decisions about what gets fused, reordered, or specialized. If you need to understand exactly what your inference engine is doing, Rullur makes it visible.

**No proprietary language.** Rullur is pure Rust -- a widely-used, open-source language with a large ecosystem. MAX requires Mojo for custom operations, which is a proprietary language with a smaller community and less mature tooling.

**Open-source license.** Rullur is Apache 2.0. MAX is commercially licensed. For academic research, open-source projects, or use cases where license terms matter, this is a significant difference.

**Memory safety.** Rust's ownership system provides compile-time guarantees against use-after-free, data races, and buffer overflows. These guarantees apply to Rullur's entire codebase, including the backend dispatch and memory management layers.

**Educational clarity.** Rullur's explicit architecture makes the relationship between model definition and hardware execution clear. You can trace a token from input through every micro-op to output. This is pedagogically valuable in a way that a compiler-based system cannot be.

**Zero compilation latency.** Rullur dispatches pre-compiled kernels in <100ns. There is no compilation step, no warm-up, and no shape-dependent recompilation. For dynamic workloads with varying batch sizes and sequence lengths, this predictability matters.

**Multi-backend from source.** Five backends (CPU, CUDA, ROCm, Metal, Vulkan) are implemented in the same codebase, feature-gated at compile time. This makes Rullur useful for studying how the same operation is implemented across different hardware targets.

---

## Decision Guide

### Choose Modular MAX if

- You need production inference with maximum throughput
- You want automatic optimization without manual kernel tuning
- Enterprise support and SLAs are required
- You need to deploy at scale with Kubernetes
- You want the broadest model compatibility (500+)
- Hardware portability across NVIDIA, AMD, and CPU is important
- You prefer the compiler to handle optimization decisions

### Choose Rullur if

- You want to understand every step of the inference pipeline
- Open-source licensing (Apache 2.0) is a requirement
- You are building Rust applications that need embedded inference
- You prefer a widely-adopted language (Rust) over a proprietary one (Mojo)
- You need Apple Metal or Vulkan backend support
- You are researching new inference techniques and need a hackable engine
- You value compile-time memory safety guarantees
- You are teaching or learning about LLM inference internals

### Consider the philosophical question

MAX and Rullur represent two valid answers to the same question: **how should inference engines handle optimization?**

- MAX says: let the compiler figure it out. Humans write the ops, the compiler fuses, specializes, and schedules them.
- Rullur says: let the developer see everything. Each op is explicit, each backend is hand-implemented, and the execution path is traceable.

If you believe compilers should do the heavy lifting (and you are willing to trust them), MAX is the better tool. If you believe engineers should understand and control every optimization (and you are willing to do the work), Rullur is the better tool.

Most production users will choose MAX (or vLLM, or SGLang). Rullur's audience is the subset of engineers and researchers who find value in the explicit approach.

---

## Further Reading

- [Feature Matrix](feature-matrix.md) -- side-by-side feature checklist
- [Rullur vs vLLM](vs-vllm.md) -- comparison with the dominant serving engine
- [Rullur vs SGLang](vs-sglang.md) -- comparison with the structured generation specialist
- [Rullur Benchmarks](../performance/benchmarks.md) -- Rullur's measured performance data
