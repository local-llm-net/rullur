# Rullur: Production-Ready LLM Inference Engine

[![Tests](https://img.shields.io/badge/tests-287%20passing-brightgreen)](https://github.com/rullur/rullur)
[![Rust](https://img.shields.io/badge/rust-1.70%2B-orange)](https://www.rust-lang.org/)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue)](LICENSE)

**Rullur** is a high-performance LLM inference engine built entirely in Rust. It provides a complete stack from HTTP API to multi-backend GPU acceleration for transformer models.

## Key Features

- **HTTP API Server**: OpenAI and vLLM compatible endpoints
- **Multi-Backend**: CPU (x86/ARM), NVIDIA CUDA, AMD ROCm, Apple Metal, Vulkan
- **Hardware Acceleration**: Tensor Cores, Matrix Cores, Flash Attention 2
- **Advanced Features**: PagedAttention KV cache, GPTQ/AWQ quantization, continuous batching
- **High Performance**: jemalloc allocator (22% faster), kernel fusion, SIMD optimization
- **Pure Rust**: Type-safe, memory-safe, minimal overhead

## Quick Start

```bash
# Clone and build (jemalloc enabled by default)
git clone https://github.com/yourusername/rullur
cd rullur
cargo build --release --package rullur-api

# Create configuration
cat > config.toml << 'EOF'
[model]
name = "llama-2-7b"
architecture = "llama"
size = "7b"

[weights]
path = "/path/to/llama-2-7b.safetensors"
format = "safetensors"

[tokenizer]
path = "/path/to/tokenizer.json"

[runtime]
backend = "auto"
max_batch_size = 8
max_seq_len = 2048

[server]
host = "0.0.0.0"
port = 8000
EOF

# Start server
cargo run --release --bin rullur-server -- --config config.toml
```

### Test the API

```bash
# OpenAI-compatible completion
curl -X POST http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "llama-2-7b", "prompt": "Hello, world!", "max_tokens": 50}'

# Chat completion
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "llama-2-7b", "messages": [{"role": "user", "content": "Hi!"}]}'

# Streaming
curl -X POST http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Write a story", "stream": true}' --no-buffer
```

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

## Crate Structure

```
rullur/
├── rullur-api           # HTTP API server
├── rullur-core          # Core types, traits, quantization
├── rullur-micro-ops     # Micro-operation definitions
├── rullur-decomposer    # Model → compute graph
├── rullur-executor      # Execution engine, KV cache, batching
├── rullur-model-loader  # Weight loading (SafeTensors, .rullur)
├── rullur-format        # Native .rullur format
├── rullur-cpu           # CPU backend (AVX-512, AVX2, NEON, SVE)
├── rullur-cuda          # NVIDIA CUDA backend
├── rullur-rocm          # AMD ROCm backend
├── rullur-metal         # Apple Metal backend
└── rullur-vulkan        # Vulkan backend
```

## Performance

| Feature | Improvement |
|---------|-------------|
| jemalloc Allocator | +22% overall, +42% concurrent |
| Tensor Cores (NVIDIA) | 10-15x vs FP32 |
| Matrix Cores (AMD) | 8-12x vs FP32 |
| Flash Attention 2 | 2x vs FA1 |
| Continuous Batching | 16x throughput |
| GPTQ INT4 | 8x memory compression |
| KV Cache | 99% FLOP reduction |

## Feature Status

### Complete
- HTTP API (OpenAI + vLLM compatible)
- 5 backend implementations
- 32 model architectures (7 phases)
- PagedAttention KV cache
- GPTQ/AWQ quantization
- Continuous batching
- LoRA adapters
- Speculative decoding
- Streaming generation
- 287+ tests passing

### Supported Model Architectures (32 Total)

| Category | Models |
|----------|--------|
| LLaMA-style | Llama, Llama3, Yi, CodeLlama, Aquila, Baichuan, InternLM |
| Mistral-style | Mistral, Mixtral, E5Mistral |
| GPT-style | GptJ, GptNeoX, Mpt, StarCoder, Falcon, Bloom |
| Qwen-style | Qwen, GteQwen, ChatGLM |
| Other Transformers | Phi, Gemma, DeepSeek, CommandR, StableLM |
| Multimodal | LLaVA, Qwen2VL, InternVL, Phi3Vision |
| MoE | Dbrx |
| State-Space | Mamba, Mamba2 |
| Embedding | Bge |

### In Progress
- CUDA kernel optimization
- Multi-GPU tensor parallelism

## Testing

```bash
# Run all tests
cargo test --workspace

# Run benchmarks
cargo bench --package rullur-cpu

# Allocator comparison
cargo bench --bench allocator_benchmark
```

## Documentation

| Document | Description |
|----------|-------------|
| [Roadmap](docs/roadmap/ROADMAP.md) | Project roadmap and status |
| [Quick Start](docs/guides/QUICK_START.md) | Getting started guide |
| [API Reference](docs/api/) | HTTP API documentation |
| [Architecture](docs/architecture/) | System architecture |
| [Backends](docs/backends/) | Backend implementations |

## Contributing

Contributions welcome! Areas for improvement:
- Performance optimizations
- Additional model architectures
- Documentation improvements
- Tests and benchmarks

## License

Apache License 2.0 - see [LICENSE](LICENSE)

## Acknowledgments

Inspired by [llama.cpp](https://github.com/ggerganov/llama.cpp), [vLLM](https://github.com/vllm-project/vllm), and [SGLang](https://github.com/sgl-project/sglang).

---

**Built in Rust. Ready for production.**
