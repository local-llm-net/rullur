# Rullur vs vLLM

A detailed comparison between Rullur and vLLM, the dominant open-source LLM serving engine.

---

## Overview

### vLLM

[vLLM](https://github.com/vllm-project/vllm) is an open-source LLM serving engine created at UC Berkeley in 2023. It introduced PagedAttention, which dramatically improved GPU memory utilization for KV caches, and has since become the default choice for production LLM serving. vLLM supports 150+ model architectures, CUDA and ROCm backends, and handles continuous batching, tensor parallelism, speculative decoding, and prefix caching out of the box.

**Key stats**: Apache 2.0, Python/C++, 150+ models, ~12,500 tok/s on H100 (Llama 70B, reported benchmarks).

### Rullur

Rullur is a Rust-based inference engine built on micro-op decomposition. Every computation is an explicit, inspectable operation dispatched to one of five hardware backends (CPU, CUDA, ROCm, Metal, Vulkan). It supports 32 model architectures with PagedAttention, GPTQ/AWQ quantization, continuous batching, and structured generation.

**Key stats**: Apache 2.0, Rust, 32 models, ~8.9 tok/s on CPU (SmolLM2-135M). Not yet benchmarked on GPU.

---

## Architecture

### vLLM's approach

vLLM is built on PyTorch with custom CUDA kernels for performance-critical paths:

```
User request
    |
    v
AsyncLLMEngine (Python)
    |
    v
Scheduler (continuous batching)
    |
    v
Model Runner (PyTorch)
    |-- PagedAttention CUDA kernels
    |-- Flash Attention integration
    |-- Custom CUDA kernels for ops
    v
GPU execution (CUDA / ROCm)
```

The engine is Python-first: the scheduler, memory manager, and API layer are all Python. Performance comes from dropping into C++/CUDA for the actual tensor operations. This means the control plane has Python's flexibility (and overhead), while the data plane runs at native speed.

### Rullur's approach

Rullur decomposes models into micro-ops and dispatches them to backend-specific implementations:

```
Model definition
    |
    v
Architecture Decomposer (Rust)
    |-- Breaks model into ~60 micro-op types
    |-- Builds computation graph
    v
Micro-op graph
    |
    v
Backend Executor (Rust)
    |-- CPU: AVX-512 / NEON SIMD
    |-- CUDA: Tensor Cores
    |-- ROCm: Matrix Cores
    |-- Metal: M-series GPU
    |-- Vulkan: SPIR-V compute
    v
Hardware
```

Everything is Rust, from the API layer to the kernel dispatch. There is no Python in the critical path, no JIT compilation, and no framework dependency. Each micro-op is a pre-compiled kernel with <100ns dispatch overhead.

### Key architectural difference

vLLM optimizes within the PyTorch ecosystem -- it uses PyTorch's tensor abstractions and extends them with custom CUDA kernels. Rullur builds from scratch with its own tensor and operation abstractions, trading ecosystem compatibility for full control and transparency.

---

## Performance

### vLLM

vLLM has published, independently verified benchmarks:

| Metric | Performance | Conditions |
|--------|-------------|------------|
| Throughput | ~12,500 tok/s | H100, Llama 70B, INT4 |
| Time to first token | 50-200 ms | Varies by model size |
| Concurrent users | 500+ | With continuous batching |
| Scaling efficiency | ~85-90% | Multi-GPU tensor parallelism |

These numbers are the result of years of optimization on CUDA, extensive profiling, and a large contributor base focused specifically on serving throughput.

### Rullur

Rullur's only measured end-to-end number:

| Metric | Performance | Conditions |
|--------|-------------|------------|
| Token generation | ~8.9 tok/s | CPU, SmolLM2-135M |
| Micro-op dispatch | <100 ns | Pre-compiled kernels |
| Dynamic batch dispatch | 871 ns/op | 15-op mixed batch |

**We have not benchmarked Rullur on GPU against vLLM.** The CPU number above is for a tiny model on consumer hardware -- it is not comparable to vLLM's H100 benchmarks. We will publish GPU numbers when they are ready.

### Honest assessment

vLLM is faster for production serving. It has years of CUDA optimization, a dedicated performance team, and the benefit of building on PyTorch's mature kernel library. Rullur's performance advantage, if any, would come from lower dispatch overhead and Rust's lack of GC pauses -- but these are marginal compared to the throughput gap on large models.

---

## Model Support

| Category | vLLM | Rullur |
|----------|------|--------|
| Total architectures | 150+ | 32 |
| Llama family | Yes | Yes |
| Mistral / Mixtral | Yes | Yes |
| Qwen | Yes | Yes |
| Falcon | Yes | Yes |
| Multimodal | Yes (many) | Yes (LLaVA, Qwen2VL, InternVL, Phi3Vision) |
| MoE models | Yes (many) | Yes (Mixtral, Dbrx) |
| State-space (Mamba) | Yes | Yes |
| Embedding models | Yes | Limited |

vLLM's model coverage is substantially broader. If you need a specific model architecture, vLLM is more likely to support it.

---

## What vLLM Does Better

**Throughput and latency.** vLLM is optimized for maximum tokens per second on NVIDIA and AMD GPUs. Years of work on CUDA kernels, memory management, and scheduling make it the benchmark that other engines measure against.

**Model coverage.** 150+ architectures means almost any popular model works out of the box. New models are typically supported within days of release.

**Production readiness.** vLLM powers production deployments at scale. It has been stress-tested under real traffic, with known failure modes and documented operational practices.

**Community and ecosystem.** A large contributor base, active Discord, extensive documentation, and integration with most ML deployment tools (Ray, Kubernetes, etc.).

**Advanced serving features.** Speculative decoding, prefix caching, chunked prefill, LoRA serving, and automatic batching are mature and well-tested.

---

## What Rullur Does Better

**Code transparency.** Every operation in Rullur is an explicit micro-op you can read, trace, and modify. There is no hidden compilation step, no opaque graph rewrite, and no framework magic. If you want to understand exactly what happens when a token is generated, Rullur makes it visible.

**Memory safety.** Rust's ownership system eliminates use-after-free, data races, and buffer overflows at compile time. In a domain where GPU memory management bugs can cause silent data corruption, this matters.

**Multi-backend architecture.** Rullur targets five backends (CPU, CUDA, ROCm, Metal, Vulkan) from a single codebase with feature-gated compilation. vLLM primarily targets CUDA and ROCm.

**Zero dispatch overhead.** Rullur uses pre-compiled kernels with <100ns dispatch. No JIT compilation means no warm-up time and predictable latency on the first request, which matters for cold-start and edge deployment scenarios.

**Extensibility.** Adding a new operation means implementing a Rust trait. There is no compiler framework to learn, no IR to understand, and no build system to fight. The pattern is explicit: define the op, implement it for each backend, wire it into the decomposer.

**Embedding in Rust applications.** Rullur is a native Rust library. If you are building a Rust application that needs inference, Rullur integrates without Python, without a subprocess, and without FFI overhead.

**Educational value.** Rullur's architecture is designed to be read. The micro-op decomposition makes the relationship between model architecture and hardware execution explicit in a way that production-optimized systems intentionally obscure.

---

## Decision Guide

### Choose vLLM if

- You need to serve LLM inference in production today
- Throughput (tokens per second) is your primary metric
- You need support for a specific model that Rullur does not cover
- You want a large community and mature ecosystem
- You are deploying on NVIDIA or AMD GPUs at scale
- You need speculative decoding, prefix caching, or advanced batching

### Choose Rullur if

- You want to understand how LLM inference works at the operation level
- You are building a Rust application that needs embedded inference
- You need inference on Apple Metal or Vulkan (not vLLM's focus)
- You are researching new attention mechanisms, quantization schemes, or scheduling strategies
- You value code transparency and the ability to trace every operation
- You want memory safety guarantees from the compiler
- You are learning and want a clean, readable codebase to study

### Use both if

- You are building a production system with vLLM but prototyping new ops in Rullur
- You want to compare architectural approaches (framework-based vs micro-op decomposition)
- You are teaching a course and need both a production reference and an educational one

---

## Further Reading

- [Feature Matrix](feature-matrix.md) -- side-by-side feature checklist
- [Rullur vs SGLang](vs-sglang.md) -- comparison with the structured generation specialist
- [Rullur vs Modular MAX](vs-modular-max.md) -- comparison with the compiler-based platform
- [Rullur Benchmarks](../performance/benchmarks.md) -- Rullur's measured performance data
