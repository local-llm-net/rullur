# Rullur: A Modular LLM Inference Engine in Rust

**Transparent internals. Extend in hours, not weeks. Rust all the way down.**

[![Tests](https://img.shields.io/badge/tests-287%20passing-brightgreen)](https://github.com/local-llm-net/rullur)
[![Rust](https://img.shields.io/badge/rust-1.70%2B-orange)](https://www.rust-lang.org/)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue)](LICENSE)

**[Website](https://rullur.local-llm.net)** · **[Docs](https://docs.local-llm.net/rullur/)** · **[GitHub](https://github.com/local-llm-net/rullur)**

Rullur is an LLM inference engine that decomposes every model into explicit micro-operations, routes them through pluggable backends, and lets you read, modify, or replace any layer of the stack. It runs 32 architectures across 5 hardware backends — all in safe Rust.

---

## Why Rullur?

| | |
|---|---|
| **Transparent by design** | Every inference step is a named micro-op in a computation graph you can inspect, print, and modify. No hidden compiler passes, no opaque runtime magic. |
| **Extend in hours** | Adding a new model architecture means writing one decomposer file and verifying backend coverage. The [Architecture Addition Guide](documentation/docs/extending/adding-models.md) walks you through it step by step. |
| **Rust all the way down** | Memory safety without a garbage collector. Zero-cost abstractions. Fearless concurrency. From the HTTP layer to CUDA FFI, every line is Rust. |
| **5 backends, one abstraction** | CPU (AVX-512, AVX2, NEON, SVE), NVIDIA CUDA (Tensor Cores, Flash Attention 2), AMD ROCm (Matrix Cores), Apple Metal (M1–M4), and Vulkan — all behind a single `Backend` trait. |

---

## Quick Start

```bash
# 1. Clone and build the CLI
git clone https://github.com/local-llm-net/rullur.git
cd rullur
cargo build --release --package rullur-cli

# 2. Download a small model for testing
./target/release/rullur download HuggingFaceTB/SmolLM2-135M

# 3. Run inference
./target/release/rullur run \
    --model ~/.cache/rullur/models/SmolLM2-135M \
    --prompt "The future of AI is" \
    --max-tokens 50

# 4. Start the API server (OpenAI-compatible)
./target/release/rullur serve \
    --model rullur \
    --host 0.0.0.0 --port 8000
```

### Test the API

```bash
# OpenAI-compatible completion
curl -s http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "rullur", "prompt": "Hello, world!", "max_tokens": 50}'

# Chat completion
curl -s http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "rullur", "messages": [{"role": "user", "content": "Hi!"}]}'
```

---

## CLI Commands

| Command | Description | Example |
|---------|-------------|---------|
| `rullur download` | Download models from HuggingFace Hub | `rullur download HuggingFaceTB/SmolLM2-135M` |
| `rullur run` | Run text generation inference | `rullur run -m ./model -p "Hello" -n 50` |
| `rullur serve` | Start OpenAI/vLLM-compatible HTTP server | `rullur serve --port 8000` |
| `rullur convert` | Convert model formats to `.rullur` | `rullur convert -i model.safetensors -o model.rullur` |
| `rullur info` | Show `.rullur` file metadata | `rullur info model.rullur` |
| `rullur validate` | Validate `.rullur` file integrity | `rullur validate model.rullur` |
| `rullur benchmark` | Benchmark loading performance | `rullur benchmark model.rullur --iterations 100` |

---

## Architecture Overview

```
  User                          Rullur
  ─────                         ──────

  rullur run                ┌──────────────────────┐
  rullur serve              │      CLI / HTTP       │
                            └──────────┬───────────┘
                                       │
                            ┌──────────▼───────────┐
                            │    Model Loader       │  SafeTensors, .rullur,
                            │    + Tokenizer        │  PyTorch weights
                            └──────────┬───────────┘
                                       │
                            ┌──────────▼───────────┐
                            │    Decomposer         │  Model → micro-op graph
                            │    (per architecture) │  32 architectures
                            └──────────┬───────────┘
                                       │
                            ┌──────────▼───────────┐
                            │    Executor           │  PagedAttention, batching,
                            │                       │  LoRA, speculative decode
                            └──────────┬───────────┘
                                       │
                  ┌────────┬───────────▼───────┬──────────┬─────────┐
                  │  CPU   │   CUDA    │ ROCm  │  Metal   │ Vulkan  │
                  │AVX-512 │  Tensor   │Matrix │  M1-M4   │ SPIR-V  │
                  │ NEON   │  Cores    │Cores  │ Unified  │  GPU    │
                  └────────┴──────────┴───────┴──────────┴─────────┘
```

---

## Crate Map

Rullur is organized as a Cargo workspace with 16 crates across four layers:

### Interface Layer

| Crate | Purpose |
|-------|---------|
| `rullur-cli` | Unified CLI binary (`rullur` command) |
| `rullur-api` | HTTP API server (OpenAI + vLLM compatible) |

### Intelligence Layer

| Crate | Purpose |
|-------|---------|
| `rullur-decomposer` | Model → computation graph (32 architecture decomposers) |
| `rullur-executor` | Graph execution, PagedAttention, batching, LoRA, structured gen |
| `rullur-compiler` | Graph optimization and fusion passes |

### Foundation Layer

| Crate | Purpose |
|-------|---------|
| `rullur-core` | Shared types, traits, error types, quantization primitives |
| `rullur-micro-ops` | Micro-operation definitions (~60 op types) |
| `rullur-model-loader` | Weight loading from SafeTensors, PyTorch, `.rullur` |
| `rullur-format` | Native `.rullur` binary format |
| `rullur-distributed` | Multi-GPU communication (NCCL, tensor parallelism) |

### Backend Layer

| Crate | Purpose |
|-------|---------|
| `rullur-cpu` | CPU backend (AVX-512, AVX2, NEON, SVE, SIMD fallback) |
| `rullur-cuda` | NVIDIA CUDA (Tensor Cores, Flash Attention 2, cuBLAS) |
| `rullur-rocm` | AMD ROCm (Matrix Cores, hipBLAS) |
| `rullur-metal` | Apple Metal (M1–M4 unified memory, Metal Performance Shaders) |
| `rullur-vulkan` | Vulkan (SPIR-V compute shaders, cross-platform GPU) |
| `rullur-bench` | Cross-backend benchmarks |

---

## How Rullur Compares

| | **Rullur** | **vLLM** | **SGLang** | **Modular MAX** |
|---|---|---|---|---|
| **Language** | Rust | Python/C++ | Python/C++ | Mojo/Python |
| **Philosophy** | Transparent micro-ops, pluggable backends | Production throughput, PagedAttention | Compiler-optimized structured gen | Graph compiler, automatic fusion |
| **Backends** | CPU, CUDA, ROCm, Metal, Vulkan | CUDA (primary), ROCm, CPU | CUDA (primary), ROCm | CUDA, ROCm, CPU |
| **Models** | 32 architectures | 150+ architectures | 50+ architectures | 500+ models |
| **Extension** | Write a decomposer + verify backend | Fork and modify Python | Fork and modify Python | Custom Mojo ops |
| **Memory safety** | Compile-time (Rust ownership) | Runtime (Python GC) | Runtime (Python GC) | Compile-time (Mojo) |
| **Maturity** | Early (research/education) | Production | Production | Production |
| **Best for** | Learning inference internals, Rust applications, custom pipelines, research | High-throughput production serving | Structured generation workloads | Enterprise deployment, hardware portability |

> Rullur is not trying to be the fastest engine on H100s. It is trying to be the engine where you can read every line, change any layer, and understand exactly what happens between prompt and token. If that matters to you more than peak throughput today, Rullur is worth exploring.

---

## Extending Rullur

Adding a new model architecture takes three phases:

### Phase 1: Decompose

Create a decomposer that breaks the model into micro-ops:

```rust
// crates/rullur-decomposer/src/your_model.rs
pub struct YourModelDecomposer { metadata: ModelMetadata }

impl YourModelDecomposer {
    pub fn decompose_layer(&self, builder: &mut GraphBuilder, input: TensorId)
        -> Result<TensorId>
    {
        // Use existing micro-ops: Gemm, RmsNorm, RoPE, FlashAttention, Swiglu...
        let normed = builder.add_op(MicroOpType::RmsNorm { eps: 1e-5, hidden_size: 4096 }, ...)?;
        let projected = builder.add_op(MicroOpType::Gemm { m: 1, n: 4096, k: 4096, .. }, ...)?;
        Ok(projected)
    }
}
```

### Phase 2: Verify backend coverage

```bash
# Check which micro-ops your decomposer uses
grep "MicroOpType::" crates/rullur-decomposer/src/your_model.rs

# Verify they're all implemented in the CPU backend
grep "MicroOpType::" crates/rullur-cpu/src/backend.rs
```

### Phase 3: Validate end-to-end

```bash
cargo test --package rullur-decomposer your_model
cargo test --package rullur-cpu
```

**Key files when extending:**

| What | Where |
|------|-------|
| Micro-op definitions | `crates/rullur-micro-ops/src/micro_op.rs` |
| CPU backend dispatch | `crates/rullur-cpu/src/backend.rs` |
| CPU op implementations | `crates/rullur-cpu/src/ops.rs` |
| Reference decomposer | `crates/rullur-decomposer/src/llama.rs` |
| Full addition guide | [Adding Models](documentation/docs/extending/adding-models.md) |

---

## Supported Model Architectures (32)

### Standard Transformers (Phases 1–3)

| Category | Architectures |
|----------|--------------|
| LLaMA-style | Llama, Llama3, Yi, CodeLlama, Aquila, Baichuan, InternLM |
| Mistral-style | Mistral, Mixtral, E5Mistral |
| GPT-style | GptJ, GptNeoX, Mpt, StarCoder, Falcon, Bloom |
| Qwen-style | Qwen, GteQwen, ChatGLM |
| Other | Phi, Gemma, DeepSeek, CommandR, StableLM |

### Specialized Architectures (Phases 4–7)

| Category | Architectures | Key Ops |
|----------|--------------|---------|
| MoE | Dbrx | MoeRouting, ConditionalExpertCompute, MoeCombine |
| State-Space | Mamba, Mamba2 | SelectiveScan, SSMDiscretize, CausalConv1D, SSD, ChunkedScan |
| Multimodal | InternVL, Phi3Vision | PatchEmbed, VisionEncoder, ViTAttention |
| Embedding | E5Mistral, GteQwen, Bge | LastTokenPooling, MeanPooling, CLSPooling, L2Normalize |

---

## Performance

### Measured (CPU, SmolLM2-135M)

| Metric | Value |
|--------|-------|
| Token generation rate | ~8.9 tokens/sec |
| Backend | CPU (Apple Silicon) |
| Quantization | FP32 |

### Optimization Features

| Feature | Effect |
|---------|--------|
| jemalloc allocator | +22% throughput, +42% concurrent |
| Flash Attention 2 | 2x vs standard attention |
| Continuous batching | Up to 16x throughput |
| GPTQ INT4 quantization | 8x memory compression |
| Tensor Cores (NVIDIA) | 10–15x vs FP32 GEMM |
| Matrix Cores (AMD) | 8–12x vs FP32 GEMM |
| Kernel fusion (RmsNorm+Gemm) | 1.3–1.7x for fused ops |
| PagedAttention KV cache | 99% FLOP reduction on cached tokens |

> These are feature-level improvements measured in isolation. End-to-end throughput on production hardware (H100, A100) has not yet been benchmarked against vLLM or SGLang. We will publish comparative numbers when they are available.

---

## Testing

```bash
# Run all tests (287+ passing)
cargo test --workspace

# Run CPU backend tests
cargo test --package rullur-cpu

# Run benchmarks
cargo bench --package rullur-cpu
cargo bench --bench allocator_benchmark
```

---

## Project Status

### Complete

- Unified CLI (`rullur download/run/serve/convert/info/validate/benchmark`)
- HTTP API server (OpenAI + vLLM compatible)
- 5 backend implementations (CPU, CUDA, ROCm, Metal, Vulkan)
- 32 model architectures across 7 implementation phases
- ~60 micro-op types (compute, attention, normalization, MoE, SSM, vision, audio)
- PagedAttention KV cache
- GPTQ/AWQ/FP8 quantization
- Continuous batching
- LoRA adapters (FusedLoraGemm)
- Speculative decoding
- Structured generation (regex/JSON constraints)
- Streaming generation
- 287+ tests passing

### In Progress

- CUDA kernel optimization
- Multi-GPU tensor parallelism
- End-to-end benchmarks vs vLLM/SGLang

---

## Contributing

Contributions are welcome. Good starting points:

- **Add a model architecture** — see the [Architecture Addition Guide](documentation/docs/extending/adding-models.md)
- **Implement a missing backend op** — check `crates/rullur-cpu/src/backend.rs` for the `_ => Err(UnsupportedOp)` catch-all
- **Write benchmarks** — compare backends, measure fusion speedups
- **Improve documentation** — fix errors, add examples, clarify explanations

---

## Documentation

| Resource | Description |
|----------|-------------|
| [Quick Start](documentation/docs/getting-started/quick-start.md) | Build, download, run, serve in 5 minutes |
| [Architecture Overview](documentation/docs/architecture/index.md) | How the crate layers work together |
| [Micro-Op Pipeline](documentation/docs/architecture/micro-op-pipeline.md) | The core abstraction: models as micro-op graphs |
| [Extending: Adding Models](documentation/docs/extending/adding-models.md) | Step-by-step guide to add a new architecture |
| [Extending: Adding Ops](documentation/docs/extending/adding-backend-ops.md) | Implement a new micro-op in a backend |
| [Micro-Op Reference](documentation/docs/extending/micro-op-reference.md) | All ~60 micro-ops with parameters and backend support |
| [Comparison: Rullur vs Others](documentation/docs/comparison/index.md) | Honest positioning vs vLLM, SGLang, Modular MAX |
| [CLI Reference](documentation/docs/user-guide/cli.md) | All 7 subcommands with flags and examples |
| [MkDocs Site](documentation/) | Full browsable documentation (`mkdocs serve`) |

---

## License

Apache License 2.0 — see [LICENSE](LICENSE).

---

## Acknowledgments

Rullur builds on ideas from [llama.cpp](https://github.com/ggerganov/llama.cpp), [vLLM](https://github.com/vllm-project/vllm), [SGLang](https://github.com/sgl-project/sglang), and [Modular MAX](https://www.modular.com/max). The micro-op decomposition approach was inspired by MLIR's progressive lowering and traditional compiler IRs.

---

## The local-llm.net stack

- [**mullama**](https://github.com/local-llm-net/mullama) — local LLM server + library, 6 native language bindings
- [**unillm**](https://github.com/local-llm-net/unillm) — modular Rust inference runtime, 47 architectures
- **rullur** **(this project)** — transparent inference engine, inspectable micro-ops
- [**smid**](https://github.com/local-llm-net/smid) — compile a known LLM deployment into an immutable bundle
- [**clowd**](https://github.com/local-llm-net/clowd) — CPU-first desktop AI assistant
- [**llmdot**](https://github.com/local-llm-net/llmdot) — local GGUF inference for .NET
- [**llamafu**](https://github.com/local-llm-net/llamafu) — on-device LLMs for Flutter
- [**cllm**](https://github.com/local-llm-net/cllm) — bare-metal C unikernel
- [**zigllm**](https://github.com/local-llm-net/zigllm) — learn LLMs by building one in Zig

Guides, tool directory and calculators: [local-llm.net](https://local-llm.net).
