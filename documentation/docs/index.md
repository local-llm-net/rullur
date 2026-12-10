# Rullur

**High-Performance LLM Inference Engine in Rust**

[![Rust](https://img.shields.io/badge/Rust-1.70%2B-orange)](https://www.rust-lang.org/)
[![Tests](https://img.shields.io/badge/Tests-287%2B%20passing-brightgreen)]()
[![Architectures](https://img.shields.io/badge/Models-32%20architectures-blue)]()
[![License](https://img.shields.io/badge/License-Apache%202.0-blue)](LICENSE)

Rullur is a production-ready inference engine for Large Language Models, built entirely in Rust for maximum performance and safety. Every operation -- from attention to sampling -- is a transparent, composable micro-op you can inspect and extend.

---

## Key Features

<div class="grid cards" markdown>

-   :microscope: **Transparent Micro-Ops**

    ---

    Every computation is a composable, inspectable micro-operation. No black-box layers -- trace, profile, and extend any step of the inference pipeline.

-   :package: **5 Hardware Backends**

    ---

    CPU (x86 AVX-512 / ARM NEON), NVIDIA CUDA (Tensor Cores), AMD ROCm (Matrix Cores), Apple Metal (M1--M4), and Vulkan (SPIR-V). Feature-gated so you only compile what you need.

-   :terminal: **Unified CLI**

    ---

    One binary, seven commands: `download`, `run`, `serve`, `convert`, `info`, `validate`, `benchmark`. No external tools required.

-   :brain: **32 Model Architectures**

    ---

    Llama 3, Mistral, Mixtral, Qwen, Falcon, Mamba, multimodal models (LLaVA, Qwen2VL), and more. GPTQ/AWQ quantization, LoRA adapters, and continuous batching included.

</div>

---

## Quick Start

Get from zero to inference in three steps:

**1. Build the CLI**

```bash
git clone https://github.com/local-llm-net/rullur/rullur.git
cd rullur
cargo build --release --package rullur-cli
```

**2. Download a model**

```bash
./target/release/rullur download HuggingFaceTB/SmolLM2-135M
```

**3. Run inference**

```bash
./target/release/rullur run \
    --model ~/.cache/rullur/models/SmolLM2-135M \
    --prompt "The future of AI is" \
    --max-tokens 50
```

That's it. No config files, no Python dependencies, no separate server process.

Want to serve an OpenAI-compatible API instead? One more command:

```bash
./target/release/rullur serve --port 8000
```

[:octicons-arrow-right-24: Full Quick Start Guide](getting-started/quick-start.md)

---

## Supported Models

Rullur supports **32 model architectures** across 7 categories:

| Category | Models |
|----------|--------|
| LLaMA-style | Llama, Llama 3, Yi, CodeLlama, Aquila, Baichuan, InternLM |
| Mistral-style | Mistral, Mixtral, E5Mistral |
| GPT-style | GptJ, GptNeoX, Mpt, StarCoder, Falcon, Bloom |
| Qwen-style | Qwen, GteQwen, ChatGLM |
| Multimodal | LLaVA, Qwen2VL, InternVL, Phi3Vision |
| MoE | Dbrx |
| State-Space | Mamba, Mamba2 |

---

## Performance

| Feature | Improvement |
|---------|-------------|
| jemalloc Allocator | +22% overall |
| Flash Attention 2 | 2x vs FA1 |
| Continuous Batching | 16x throughput |
| GPTQ INT4 | 8x memory compression |
| Tensor Cores (NVIDIA) | 10--15x vs FP32 |

---

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    Unified CLI                           │
│  download, run, serve, convert, info, validate, bench   │
└──────────────────────────┬──────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────┐
│                   HTTP API Layer                         │
│  OpenAI + vLLM compatible endpoints, SSE streaming      │
└──────────────────────────┬──────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────┐
│                 Inference Engine                         │
│  TextGenerator, StreamingGenerator, Sampling            │
└──────────────────────────┬──────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────┐
│                  Executor Layer                          │
│  PagedAttention, Continuous Batching, LoRA, Speculative │
└──────────────────────────┬──────────────────────────────┘
                           │
┌──────────────────────────▼──────────────────────────────┐
│               Backend Abstraction                        │
│  ┌────────┬────────┬────────┬────────┬────────┐        │
│  │  CPU   │  CUDA  │  ROCm  │  Metal │ Vulkan │        │
│  │AVX-512 │ Tensor │ Matrix │ M1-M4  │ SPIR-V │        │
│  │ NEON   │ Cores  │ Cores  │Unified │  GPU   │        │
│  └────────┴────────┴────────┴────────┴────────┘        │
└─────────────────────────────────────────────────────────┘
```

---

## Getting Started

<div class="grid cards" markdown>

-   :material-clock-fast: **5-Minute Quick Start**

    ---

    Build Rullur, download a model, and run your first inference in minutes.

    [:octicons-arrow-right-24: Quick Start](getting-started/quick-start.md)

-   :material-download: **Installation**

    ---

    Platform-specific build instructions for Linux, macOS, and Windows with GPU support.

    [:octicons-arrow-right-24: Installation](getting-started/installation.md)

-   :material-api: **API Reference**

    ---

    Complete HTTP API documentation with request/response examples.

    [:octicons-arrow-right-24: API Reference](user-guide/api-reference.md)

-   :material-docker: **Deployment**

    ---

    Deploy with Docker, Docker Compose, or Kubernetes.

    [:octicons-arrow-right-24: Deployment](deployment/index.md)

</div>

---

## License

Rullur is released under the Apache License 2.0.
