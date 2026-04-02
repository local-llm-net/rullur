# Rullur vs SGLang

A detailed comparison between Rullur and SGLang, the inference engine optimized for structured generation and multi-turn workloads.

---

## Overview

### SGLang

[SGLang](https://github.com/sgl-project/sglang) is an open-source serving framework started in 2024 that focuses on fast structured generation and efficient multi-turn conversations. Its two key innovations are RadixAttention (a prefix tree for KV cache sharing across requests) and a compressed finite state machine for structured output (3x faster than Outlines for constrained decoding). SGLang has been deployed across 400K+ GPU instances and supports 50+ model architectures.

**Key stats**: Apache 2.0, Python/C++, 50+ models, ~16,200 tok/s (claimed benchmarks, Llama 70B).

### Rullur

Rullur is a Rust-based inference engine built on micro-op decomposition with five hardware backends. It supports PagedAttention for KV cache management and includes its own structured generation system (regex and JSON constraints via `StructuredGenerator`).

**Key stats**: Apache 2.0, Rust, 32 models, ~8.9 tok/s on CPU (SmolLM2-135M). Not yet benchmarked on GPU.

---

## Architecture

### SGLang's approach

SGLang is built as a Python runtime with Triton and CUDA kernels:

```
User program (SGLang frontend DSL)
    |
    v
SGLang Runtime (Python)
    |-- RadixAttention: prefix tree KV cache
    |-- Compressed FSM: structured generation
    |-- Scheduler: continuous batching
    v
Triton / CUDA kernels
    |-- FlashInfer attention kernels
    |-- Custom Triton kernels
    v
GPU execution (CUDA / ROCm)
```

SGLang's distinctive feature is its **frontend DSL** -- a Python-embedded language for expressing multi-turn LLM programs with branching, loops, and structured constraints. The runtime then optimizes execution across these programs using RadixAttention to share computation between requests with common prefixes.

### Rullur's approach

```
Model definition
    |
    v
Architecture Decomposer (Rust)
    |-- ~60 micro-op types
    |-- Explicit computation graph
    v
Executor (Rust)
    |-- PagedAttention for KV cache
    |-- StructuredGenerator for constrained output
    |-- Continuous batching
    v
Backend (CPU / CUDA / ROCm / Metal / Vulkan)
```

Rullur does not have a frontend DSL. It operates at the engine level: you define models as micro-op graphs and execute them through backend-specific implementations. Structured generation is a feature of the executor, not a language-level construct.

---

## Key Innovation Comparison

### KV Cache: RadixAttention vs PagedAttention

**SGLang's RadixAttention** organizes the KV cache as a radix tree (prefix tree), where common prefixes between requests share cached key-value tensors. This is especially effective for:

- Multi-turn conversations (the conversation history is a shared prefix)
- Batch requests with the same system prompt
- Tree-of-thought and branching generation patterns

**Rullur's PagedAttention** (adapted from vLLM's design) manages KV cache in fixed-size pages, allowing non-contiguous memory allocation. This reduces memory waste from fragmentation but does not share computation between requests with common prefixes.

| Aspect | RadixAttention (SGLang) | PagedAttention (Rullur) |
|--------|------------------------|------------------------|
| Prefix sharing | Yes -- automatic across requests | No |
| Memory efficiency | High (shared prefixes) | High (paged allocation) |
| Multi-turn optimization | Strong | Standard |
| Implementation complexity | Higher | Moderate |
| Best for | Multi-turn, shared-prefix workloads | General serving |

RadixAttention is a genuine innovation that gives SGLang measurable advantages on multi-turn and shared-prefix workloads. Rullur's PagedAttention is solid but does not capture this optimization.

### Structured Generation: Compressed FSM vs StructuredGenerator

**SGLang's compressed FSM** constrains token generation to match a grammar (JSON schema, regex) using a finite state machine that operates on compressed token-level transitions. This is reportedly 3x faster than Outlines, the previous standard.

**Rullur's StructuredGenerator** provides regex and JSON constraints through `Constraint` and `TokenMask` types that filter the logits during sampling. Rullur also has a separate `ConstraintType` + `Vocabulary`-based API in its structured generation module.

| Aspect | Compressed FSM (SGLang) | StructuredGenerator (Rullur) |
|--------|------------------------|------------------------------|
| Speed | 3x faster than Outlines (claimed) | Not benchmarked against SGLang |
| JSON schema | Yes | Yes |
| Regex | Yes | Yes |
| Grammar | Yes (context-free) | Limited |
| Token-level compression | Yes | No |
| Integration | Language-level (DSL) | API-level (executor) |

SGLang's structured generation is more mature and faster. It benefits from operating at the language level, where the runtime can plan ahead across multiple generation steps.

---

## Performance

### SGLang

SGLang publishes competitive benchmarks:

| Metric | Performance | Conditions |
|--------|-------------|------------|
| Throughput | ~16,200 tok/s | Claimed, Llama 70B |
| Structured gen | 3x faster than Outlines | JSON/regex constrained |
| Deployments | 400K+ GPU instances | Production usage |
| Multi-turn | Significant speedup via prefix sharing | RadixAttention |

SGLang often outperforms vLLM on multi-turn and structured generation workloads due to RadixAttention and the compressed FSM.

### Rullur

| Metric | Performance | Conditions |
|--------|-------------|------------|
| Token generation | ~8.9 tok/s | CPU, SmolLM2-135M |
| Micro-op dispatch | <100 ns | Pre-compiled kernels |

**Rullur has not been benchmarked against SGLang on comparable hardware.** The numbers above are not comparable -- different models, different hardware, different workloads.

---

## What SGLang Does Better

**Structured generation speed.** SGLang's compressed FSM is purpose-built for constrained decoding and is measurably faster than alternatives. If your workload involves heavy JSON or regex-constrained output, SGLang is the current leader.

**Multi-turn performance.** RadixAttention's prefix sharing means repeated context (system prompts, conversation history) is computed once and reused. For chatbot and agent workloads, this translates directly to lower latency and higher throughput.

**Frontend DSL.** SGLang's Python DSL lets you express complex LLM programs (branching, loops, multi-call patterns) that the runtime optimizes holistically. Rullur has no equivalent.

**Throughput.** On GPU, SGLang achieves throughput competitive with or exceeding vLLM, especially on workloads that benefit from prefix sharing.

**Production scale.** 400K+ GPU deployments provide confidence that SGLang works at scale.

---

## What Rullur Does Better

**Code transparency.** Rullur's micro-op decomposition makes every computation step explicit and inspectable. SGLang's optimization happens inside the runtime -- effective, but harder to trace and modify.

**Memory safety.** Rust's type system and ownership model eliminate memory safety bugs at compile time. SGLang, being Python/C++, relies on careful manual memory management in its C++ kernels.

**Multi-backend support.** Rullur supports CPU, CUDA, ROCm, Metal, and Vulkan from a single codebase. SGLang primarily targets CUDA and ROCm.

**No Python dependency.** Rullur is a pure Rust library. It can be embedded in applications without a Python runtime, which matters for edge deployment, WASM targets, and systems where Python is not available.

**Zero dispatch overhead.** Pre-compiled micro-op kernels dispatch in <100ns with no JIT warm-up. SGLang uses Triton kernels that have JIT compilation overhead on first use.

**Extensibility pattern.** Adding a new operation in Rullur means implementing a Rust trait for each backend. The pattern is uniform, type-checked, and does not require understanding a compiler framework.

**Educational clarity.** Rullur's architecture is designed to be read and understood. The explicit decomposition of models into micro-ops makes it an excellent learning resource for how inference engines work internally.

---

## Decision Guide

### Choose SGLang if

- Structured generation (JSON, regex, grammar) is a primary use case
- You are running multi-turn chatbot or agent workloads with shared context
- You want a Python DSL for expressing complex LLM programs
- You need production-level throughput on NVIDIA or AMD GPUs
- You want the performance benefits of RadixAttention

### Choose Rullur if

- You want to understand how inference engines work at the operation level
- You are building a Rust application that needs embedded inference
- You need Apple Metal or Vulkan backend support
- You are researching new KV cache management strategies or attention mechanisms
- You want compile-time memory safety guarantees
- You want a clean, hackable codebase for experimentation
- You do not need or want a Python dependency

### Consider both if

- You are researching structured generation and want to understand different approaches (compressed FSM vs token masking)
- You are studying KV cache strategies (RadixAttention vs PagedAttention)
- You want to prototype new ideas in Rullur's transparent architecture and then compare against SGLang's optimized implementation

---

## Further Reading

- [Feature Matrix](feature-matrix.md) -- side-by-side feature checklist
- [Rullur vs vLLM](vs-vllm.md) -- comparison with the dominant serving engine
- [Rullur vs Modular MAX](vs-modular-max.md) -- comparison with the compiler-based platform
- [Rullur Benchmarks](../performance/benchmarks.md) -- Rullur's measured performance data
