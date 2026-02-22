# Rullur

**High-Performance LLM Inference Engine in Rust**

Rullur is a production-ready inference engine for Large Language Models, built entirely in Rust for maximum performance and safety.

---

## Key Features

<div class="grid cards" markdown>

-   :rocket: **High Performance**

    ---

    jemalloc allocator (22% faster), SIMD optimization, kernel fusion, and Flash Attention 2 support.

-   :package: **Multi-Backend**

    ---

    CPU (x86/ARM), NVIDIA CUDA, AMD ROCm, Apple Metal, and Vulkan support out of the box.

-   :globe_with_meridians: **OpenAI Compatible**

    ---

    Drop-in replacement for OpenAI API. Works with existing SDKs and clients.

-   :zap: **Advanced Features**

    ---

    PagedAttention KV cache, GPTQ/AWQ quantization, continuous batching, LoRA adapters.

</div>

---

## Quick Example

Start the server:

```bash
cargo run --release --bin rullur-server -- \
    --model llama-2-7b \
    --tokenizer /path/to/tokenizer.json
```

Make a request:

=== "cURL"

    ```bash
    curl -X POST http://localhost:8000/v1/completions \
      -H "Content-Type: application/json" \
      -d '{
        "model": "llama-2-7b",
        "prompt": "Hello, world!",
        "max_tokens": 50
      }'
    ```

=== "Python"

    ```python
    import openai

    openai.api_base = "http://localhost:8000/v1"
    openai.api_key = "dummy"

    response = openai.Completion.create(
        model="llama-2-7b",
        prompt="Hello, world!",
        max_tokens=50
    )
    print(response.choices[0].text)
    ```

---

## Supported Models

Rullur supports **32 model architectures** across 7 categories:

| Category | Models |
|----------|--------|
| LLaMA-style | Llama, Llama3, Yi, CodeLlama, Aquila, Baichuan, InternLM |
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
| Tensor Cores (NVIDIA) | 10-15x vs FP32 |

---

## Getting Started

<div class="grid cards" markdown>

-   :material-clock-fast: **5-Minute Quick Start**

    ---

    Get Rullur running in 5 minutes with our quick start guide.

    [:octicons-arrow-right-24: Quick Start](getting-started/quick-start.md)

-   :material-download: **Installation**

    ---

    Platform-specific installation instructions for Linux, macOS, and Windows.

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

## Architecture

```
┌─────────────────────────────────────────────────────────┐
│                    HTTP API Layer                        │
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

## License

Rullur is released under the Apache License 2.0.
