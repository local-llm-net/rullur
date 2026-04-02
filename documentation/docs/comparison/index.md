# How Rullur Compares

An honest look at where Rullur fits in the LLM inference landscape.

---

## The Landscape

The LLM inference ecosystem spans a spectrum from battle-tested production systems to research-oriented frameworks. Here is where the major players sit:

```
Production-Proven                                    Research / Education
      |                                                        |
      |  vLLM          SGLang        Modular MAX           Rullur
      |  (2023)        (2024)        (2024)                (2025)
      |  150+ models   50+ models    500+ models           32 models
      |  12,500 t/s    16,200 t/s    16%>vLLM              ~8.9 t/s (CPU)
      |  CUDA/ROCm     CUDA/ROCm     CUDA/ROCm/CPU        5 backends
      |                                                        |
      |  Optimized for throughput,                  Optimized for clarity,
      |  scale, and uptime                          extensibility, and learning
      |                                                        |
      v                                                        v
  "Deploy this today"                              "Understand how this works"
```

Rullur does not pretend to be a production throughput champion. It occupies a different niche: a transparent, type-safe inference engine designed for researchers, Rust developers, and anyone who wants to understand LLM inference from the inside out.

---

## Summary Comparison

| Aspect | **Rullur** | **vLLM** | **SGLang** | **Modular MAX** |
|--------|-----------|----------|------------|-----------------|
| **Language** | Rust | Python / C++ | Python / C++ | Mojo / Python |
| **License** | Apache 2.0 | Apache 2.0 | Apache 2.0 | Commercial |
| **Architecture** | Micro-op decomposition | PyTorch + custom CUDA | Python runtime + Triton | MLIR graph compiler |
| **Model count** | 32 | 150+ | 50+ | 500+ |
| **Backends** | CPU, CUDA, ROCm, Metal, Vulkan | CUDA, ROCm, CPU | CUDA, ROCm | CUDA, ROCm, CPU |
| **Key innovation** | Explicit micro-ops, 5 backends | PagedAttention | RadixAttention | Automatic kernel fusion |
| **Throughput** | ~8.9 tok/s (CPU, SmolLM2-135M) | ~12,500 tok/s (H100, 70B) | ~16,200 tok/s (claimed, 70B) | 16% faster than vLLM (Qwen3-8B) |
| **Maturity** | Early stage | Production-proven | Production-proven | Production-ready |
| **Best for** | Learning, Rust apps, research | Production serving at scale | Structured gen, multi-turn | Enterprise deployment |

---

## Where Rullur Stands

### What Rullur is

Rullur is a **transparent inference engine** where every computation -- from attention to sampling -- is a composable, inspectable micro-op. It is built in Rust for memory safety and type correctness, with pluggable backends spanning five hardware targets.

If you want to:

- **Understand** how LLM inference actually works at the operation level
- **Extend** an inference engine with custom ops in a type-safe language
- **Embed** inference in a Rust application without Python dependencies
- **Research** new attention mechanisms, quantization schemes, or scheduling strategies

...then Rullur is designed for you.

### What Rullur is not

Rullur is **not yet a production throughput competitor** to vLLM, SGLang, or Modular MAX. It has:

- No published GPU benchmarks against these systems
- A smaller model catalog (32 vs 150+)
- Less battle-testing in production environments
- A smaller community and ecosystem

We are honest about this because we think it matters. If you need to serve millions of requests today, use vLLM or SGLang. If you need enterprise deployment with automatic optimization, look at Modular MAX. Rullur's value lies elsewhere.

### Genuine strengths

- **Transparency**: Every micro-op is explicit. No hidden compilation, no opaque graph rewrites.
- **Type safety**: Rust's ownership system catches entire categories of bugs at compile time.
- **Multi-backend**: Five hardware backends from a single codebase, feature-gated at compile time.
- **Zero dispatch overhead**: Pre-compiled kernels with <100ns dispatch. No JIT compilation latency.
- **Extensibility**: Adding a new op means implementing a Rust trait for each backend -- no compiler framework required.
- **Educational value**: The cleanest path from "how does inference work?" to "I can modify it myself."

---

## Detailed Comparisons

Dive deeper into how Rullur compares with each specific engine:

| Comparison | Focus |
|------------|-------|
| [Rullur vs vLLM](vs-vllm.md) | The dominant open-source serving engine |
| [Rullur vs SGLang](vs-sglang.md) | The structured generation specialist |
| [Rullur vs Modular MAX](vs-modular-max.md) | The compiler-based enterprise platform |
| [Feature Matrix](feature-matrix.md) | Side-by-side feature checklist across all four |

---

## A Note on Benchmarks

The throughput numbers cited for vLLM, SGLang, and Modular MAX come from their published benchmarks, often run on NVIDIA H100 GPUs with large models (Llama 70B or Qwen3-8B). Rullur's only measured number so far is ~8.9 tokens/second on CPU with SmolLM2-135M -- a completely different hardware and model class.

We have not yet run GPU benchmarks against these systems. When we do, we will publish the results here with full methodology. Until then, we avoid making performance claims we cannot back up.

---

## Choosing the Right Tool

| If you need... | Use |
|----------------|-----|
| Maximum throughput in production | vLLM or SGLang |
| Fast structured generation (JSON, regex) | SGLang |
| Enterprise deployment with automatic optimization | Modular MAX |
| Transparent, hackable inference in Rust | **Rullur** |
| Learning how LLM inference works | **Rullur** |
| Embedding inference in a Rust application | **Rullur** |
| Custom research on attention, quantization, or scheduling | **Rullur** |
