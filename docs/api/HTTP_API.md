# HTTP API Reference

**Status:** Production Ready
**Last Updated:** February 2026

---

## Overview

Rullur provides a comprehensive HTTP API server that is fully compatible with OpenAI and vLLM clients. The API supports both synchronous and streaming generation, with multi-backend support (CPU, CUDA).

---

## Features

### OpenAI-Compatible API
- **POST /v1/completions** - Text completion
- **POST /v1/chat/completions** - Chat completion
- **GET /v1/models** - List available models
- Full OpenAI API spec compliance
- Drop-in replacement for OpenAI SDK

### vLLM-Compatible API
- **POST /generate** - vLLM-style generation
- **GET /health** - Health check
- **GET /metrics** - Performance metrics
- Compatible with vLLM Python clients

### Advanced Features
- **Server-Sent Events (SSE)** - Streaming responses
- **Request Batching** - Automatic batching in engine
- **Token Tracking** - Prompt/completion token counts
- **CORS Support** - Cross-origin requests enabled
- **Structured Logging** - Tracing with multiple log levels
- **Multi-Backend** - CPU (always), CUDA (optional)

---

## Quick Start

### Starting the Server

```bash
# Basic usage
cargo run --bin rullur-server -- \
    --model llama-2-7b \
    --tokenizer /path/to/tokenizer.json

# With backend selection
cargo run --bin rullur-server -- \
    --host 0.0.0.0 \
    --port 8080 \
    --model llama-2-7b \
    --tokenizer /path/to/tokenizer.json \
    --backend cpu \
    --log-level debug

# CUDA backend (if available)
cargo run --bin rullur-server --features cuda -- --backend cuda
```

### Test the API

```bash
# Completion
curl -X POST http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "llama-2-7b", "prompt": "Hello", "max_tokens": 20}'

# Chat
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama-2-7b",
    "messages": [{"role": "user", "content": "Hi"}],
    "max_tokens": 50
  }'

# vLLM generate
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "What is AI?", "max_tokens": 100}'

# Health check
curl http://localhost:8000/health

# Metrics
curl http://localhost:8000/metrics
```

### Python Client

```python
import openai

openai.api_base = "http://localhost:8000/v1"
openai.api_key = "dummy"

# Completion
response = openai.Completion.create(
    model="llama-2-7b",
    prompt="The capital of France is",
    max_tokens=10
)
print(response.choices[0].text)

# Chat
response = openai.ChatCompletion.create(
    model="llama-2-7b",
    messages=[{"role": "user", "content": "Hello!"}],
    max_tokens=50
)
print(response.choices[0].message.content)

# Streaming
for chunk in openai.Completion.create(
    model="llama-2-7b",
    prompt="Write a haiku",
    stream=True
):
    print(chunk.choices[0].text, end="")
```

---

## API Endpoints

### OpenAI-Compatible

| Method | Path | Description |
|--------|------|-------------|
| POST | `/v1/completions` | Generate text completion |
| POST | `/v1/chat/completions` | Generate chat completion |
| GET | `/v1/models` | List available models |

### vLLM-Compatible

| Method | Path | Description |
|--------|------|-------------|
| POST | `/generate` | Generate text (vLLM format) |
| GET | `/health` | Health check |
| GET | `/metrics` | Performance metrics |

---

## Request/Response Types

### Completion Request

```json
{
  "model": "llama-2-7b",
  "prompt": "Hello, world!",
  "max_tokens": 50,
  "temperature": 0.7,
  "top_p": 0.9,
  "top_k": 40,
  "n": 1,
  "stream": false,
  "stop": ["\n\n"],
  "presence_penalty": 0.0,
  "frequency_penalty": 0.0
}
```

### Chat Completion Request

```json
{
  "model": "llama-2-7b",
  "messages": [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "Hello!"}
  ],
  "max_tokens": 100,
  "temperature": 0.7,
  "stream": false
}
```

### Generate Request (vLLM)

```json
{
  "prompt": "What is AI?",
  "sampling_params": {
    "max_tokens": 100,
    "temperature": 0.8,
    "top_p": 0.95,
    "top_k": 50,
    "stop": ["\n"]
  },
  "request_id": "optional-id"
}
```

### Completion Response

```json
{
  "id": "cmpl-abc123",
  "object": "text_completion",
  "created": 1704067200,
  "model": "llama-2-7b",
  "choices": [
    {
      "text": " The capital of France is Paris.",
      "index": 0,
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 10,
    "completion_tokens": 7,
    "total_tokens": 17
  }
}
```

---

## Streaming

Both completion endpoints support streaming via Server-Sent Events (SSE).

### Request

```json
{
  "model": "llama-2-7b",
  "prompt": "Write a story",
  "stream": true,
  "max_tokens": 200
}
```

### Response (SSE)

```
data: {"choices":[{"delta":{"content":"Once"},"index":0}]}

data: {"choices":[{"delta":{"content":" upon"},"index":0}]}

data: {"choices":[{"delta":{"content":" a"},"index":0}]}

data: [DONE]
```

---

## Metrics

The `/metrics` endpoint provides performance statistics:

```json
{
  "num_requests_running": 2,
  "num_requests_waiting": 5,
  "num_requests_completed": 1234,
  "num_requests_failed": 12,
  "avg_generation_time": 0.543,
  "avg_tokens_per_second": 45.2,
  "gpu_cache_usage": 0.75
}
```

---

## Error Handling

### Error Response Format

```json
{
  "error": {
    "message": "Error description",
    "type": "invalid_request_error",
    "code": null
  }
}
```

### Error Types

| Error | HTTP Status | Description |
|-------|-------------|-------------|
| `invalid_request_error` | 400 | Malformed request |
| `model_not_found` | 404 | Model doesn't exist |
| `inference_error` | 500 | Generation failed |
| `internal_error` | 500 | Server error |
| `service_unavailable` | 503 | Server overloaded |
| `rate_limit_exceeded` | 429 | Too many requests |

---

## Backend Selection

Rullur supports multiple backends:

| Backend | Description | Flag |
|---------|-------------|------|
| CPU | Always available, SIMD optimized | `--backend cpu` |
| CUDA | NVIDIA GPU with Tensor Cores | `--backend cuda` |
| Auto | Tries CUDA first, falls back to CPU | `--backend auto` |

```bash
# CUDA backend requires feature flag
cargo run --bin rullur-server --features cuda -- --backend cuda
```

---

## Architecture

```
┌─────────────────────────────────────────────────┐
│                 HTTP Clients                    │
│   (OpenAI SDK, cURL, Python requests, etc.)    │
└──────────────────┬──────────────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────────────┐
│              Axum HTTP Server                   │
│  - CORS middleware                              │
│  - Tracing middleware                           │
│  - Routes: /v1/*, /generate, /health, /metrics  │
└──────────────────┬──────────────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────────────┐
│            Inference Engine                     │
│  - TextGenerator (sync generation)              │
│  - StreamingGenerator (async streaming)         │
│  - Tokenizer (encode/decode)                    │
│  - Statistics tracking                          │
└──────────────────┬──────────────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────────────┐
│         Rullur Core (Model Execution)           │
│  - PagedAttention KV cache                      │
│  - GPTQ quantization                            │
│  - Multi-backend (CPU, CUDA, Metal, Vulkan)     │
└─────────────────────────────────────────────────┘
```

---

## Configuration

### Server Configuration

```rust
pub struct ApiServerConfig {
    pub host: String,           // Default: "0.0.0.0"
    pub port: u16,              // Default: 8000
    pub model_name: String,
    pub tokenizer_path: String,
    pub enable_cors: bool,      // Default: true
    pub backend: BackendSelection,
}
```

### CLI Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `--host` | Server host | 0.0.0.0 |
| `--port` | Server port | 8000 |
| `--model` | Model name | required |
| `--tokenizer` | Tokenizer path | required |
| `--backend` | Backend (cpu/cuda/auto) | auto |
| `--log-level` | Log level | info |

---

## Dependencies

| Crate | Purpose |
|-------|---------|
| `axum` | HTTP web framework |
| `tokio` | Async runtime |
| `serde` / `serde_json` | JSON serialization |
| `tower-http` | CORS & tracing middleware |
| `tracing` | Structured logging |
| `uuid` | Request ID generation |
| `tokenizers` | HuggingFace tokenizer |
| `clap` | CLI argument parsing |

---

## Testing

```bash
# Run API tests
cargo test --package rullur-api

# Start server and test manually
cargo run --bin rullur-server -- --model test --tokenizer tokenizer.json

# Test endpoints
curl http://localhost:8000/health
curl http://localhost:8000/v1/models
```

---

## Future Enhancements

- [ ] Authentication (API key support)
- [ ] Rate limiting (per-user limits)
- [ ] WebSocket support (lower latency)
- [ ] Prometheus metrics export
- [ ] Multi-model serving
- [ ] Model hot-swapping

---

**Full OpenAI and vLLM API compatibility. Production-ready.**
