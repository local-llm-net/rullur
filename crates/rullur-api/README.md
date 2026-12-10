# Rullur HTTP API

**vLLM and SGLang compatible HTTP API server for LLM inference.**

Provides OpenAI-compatible endpoints and vLLM-specific APIs for high-performance text generation.

---

## Features

✅ **OpenAI-Compatible API**
- `/v1/completions` - Text completion
- `/v1/chat/completions` - Chat completion
- `/v1/models` - List models

✅ **vLLM-Compatible API**
- `/generate` - Generate text (vLLM format)
- `/health` - Health check
- `/metrics` - Performance metrics

✅ **Advanced Features**
- Streaming support (Server-Sent Events)
- Request batching
- Token usage tracking
- CORS support
- Structured logging

---

## Quick Start

### Installation

```bash
cd crates/rullur-api
cargo build --release
```

### Running the Server

```bash
# Basic usage
cargo run --bin rullur-server -- \
    --model llama-2-7b \
    --tokenizer /path/to/tokenizer.json

# With custom port
cargo run --bin rullur-server -- \
    --host 0.0.0.0 \
    --port 8080 \
    --model llama-2-7b \
    --tokenizer /path/to/tokenizer.json

# With debug logging
cargo run --bin rullur-server -- \
    --log-level debug \
    --model llama-2-7b \
    --tokenizer /path/to/tokenizer.json
```

### Command-Line Options

```
Options:
  --host <HOST>            Host to bind to [default: 0.0.0.0]
  --port <PORT>            Port to bind to [default: 8000]
  --model <MODEL>          Model name [default: rullur]
  --tokenizer <PATH>       Path to tokenizer file [default: tokenizer.json]
  --no-cors                Disable CORS
  --log-level <LEVEL>      Log level (trace, debug, info, warn, error) [default: info]
  -h, --help               Print help
  -V, --version            Print version
```

---

## API Endpoints

### OpenAI-Compatible Endpoints

#### 1. Create Completion

**POST /v1/completions**

Generate text completion from a prompt.

**Request:**
```json
{
  "model": "llama-2-7b",
  "prompt": "Once upon a time",
  "max_tokens": 100,
  "temperature": 0.8,
  "top_p": 0.95,
  "n": 1,
  "stream": false,
  "stop": ["\n\n"]
}
```

**Response:**
```json
{
  "id": "cmpl-123e4567-e89b-12d3-a456-426614174000",
  "object": "text_completion",
  "created": 1677649420,
  "model": "llama-2-7b",
  "choices": [
    {
      "text": " there was a...",
      "index": 0,
      "logprobs": null,
      "finish_reason": "length"
    }
  ],
  "usage": {
    "prompt_tokens": 4,
    "completion_tokens": 100,
    "total_tokens": 104
  }
}
```

**cURL Example:**
```bash
curl -X POST http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama-2-7b",
    "prompt": "Write a haiku about programming:",
    "max_tokens": 50,
    "temperature": 0.7
  }'
```

---

#### 2. Create Chat Completion

**POST /v1/chat/completions**

Generate chat completion from messages.

**Request:**
```json
{
  "model": "llama-2-7b",
  "messages": [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "What is the capital of France?"}
  ],
  "max_tokens": 50,
  "temperature": 0.7,
  "top_p": 0.95
}
```

**Response:**
```json
{
  "id": "chatcmpl-123e4567-e89b-12d3-a456-426614174000",
  "object": "chat.completion",
  "created": 1677649420,
  "model": "llama-2-7b",
  "choices": [
    {
      "index": 0,
      "message": {
        "role": "assistant",
        "content": "The capital of France is Paris."
      },
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 24,
    "completion_tokens": 8,
    "total_tokens": 32
  }
}
```

**cURL Example:**
```bash
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama-2-7b",
    "messages": [
      {"role": "user", "content": "Hello, how are you?"}
    ],
    "max_tokens": 100
  }'
```

---

#### 3. List Models

**GET /v1/models**

List available models.

**Response:**
```json
{
  "object": "list",
  "data": [
    {
      "id": "llama-2-7b",
      "object": "model",
      "created": 1677649420,
      "owned_by": "rullur"
    }
  ]
}
```

**cURL Example:**
```bash
curl http://localhost:8000/v1/models
```

---

### vLLM-Compatible Endpoints

#### 1. Generate

**POST /generate**

Generate text (vLLM format).

**Request:**
```json
{
  "prompt": "The meaning of life is",
  "max_tokens": 100,
  "temperature": 0.8,
  "top_p": 0.95,
  "top_k": 50,
  "n": 1,
  "stop": ["\n\n"],
  "request_id": "custom-request-id"
}
```

**Response:**
```json
{
  "request_id": "custom-request-id",
  "outputs": [
    {
      "text": " 42, according to...",
      "tokens": [123, 456, 789],
      "finish_reason": "length",
      "logprobs": null
    }
  ],
  "prompt_tokens": 5,
  "generation_time": 0.543
}
```

**cURL Example:**
```bash
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "What is 2+2?",
    "max_tokens": 10,
    "temperature": 0.1
  }'
```

---

#### 2. Health Check

**GET /health**

Check server health.

**Response:**
```json
{
  "status": "ok",
  "version": "0.1.0",
  "model_loaded": true
}
```

**cURL Example:**
```bash
curl http://localhost:8000/health
```

---

#### 3. Metrics

**GET /metrics**

Get performance metrics.

**Response:**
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

**cURL Example:**
```bash
curl http://localhost:8000/metrics
```

---

## Streaming Support

Both completion endpoints support streaming via Server-Sent Events (SSE).

### Streaming Completion

**Request:**
```json
{
  "model": "llama-2-7b",
  "prompt": "Write a story",
  "max_tokens": 200,
  "stream": true
}
```

**Response (SSE stream):**
```
data: [STARTING]

data: Generated

data:  streaming

data:  response

data: [DONE]
```

**cURL Example:**
```bash
curl -X POST http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama-2-7b",
    "prompt": "Tell me a joke",
    "max_tokens": 50,
    "stream": true
  }' \
  --no-buffer
```

---

## Python Client Examples

### Using OpenAI Python Client

```python
import openai

# Configure base URL
openai.api_base = "http://localhost:8000/v1"
openai.api_key = "dummy"  # Not required but library needs it

# Completion
response = openai.Completion.create(
    model="llama-2-7b",
    prompt="The capital of France is",
    max_tokens=10,
    temperature=0.7
)
print(response.choices[0].text)

# Chat completion
response = openai.ChatCompletion.create(
    model="llama-2-7b",
    messages=[
        {"role": "user", "content": "Hello!"}
    ],
    max_tokens=50
)
print(response.choices[0].message.content)

# Streaming
for chunk in openai.Completion.create(
    model="llama-2-7b",
    prompt="Write a haiku",
    max_tokens=50,
    stream=True
):
    print(chunk.choices[0].text, end="")
```

### Using Requests

```python
import requests

# Completion
response = requests.post(
    "http://localhost:8000/v1/completions",
    json={
        "model": "llama-2-7b",
        "prompt": "Hello, world!",
        "max_tokens": 20,
        "temperature": 0.7
    }
)
print(response.json())

# vLLM-style generate
response = requests.post(
    "http://localhost:8000/generate",
    json={
        "prompt": "What is AI?",
        "max_tokens": 100,
        "temperature": 0.8
    }
)
print(response.json())

# Health check
response = requests.get("http://localhost:8000/health")
print(response.json())

# Metrics
response = requests.get("http://localhost:8000/metrics")
print(response.json())
```

---

## Request Parameters

### Common Parameters

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `model` | string | required | Model name |
| `max_tokens` | integer | 16 | Maximum tokens to generate |
| `temperature` | float | 1.0 | Sampling temperature (0.0-2.0) |
| `top_p` | float | 1.0 | Nucleus sampling threshold |
| `top_k` | integer | null | Top-k sampling |
| `n` | integer | 1 | Number of completions |
| `stream` | boolean | false | Enable streaming |
| `stop` | array | null | Stop sequences |

### Completion-Specific

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `prompt` | string/array | required | Prompt text |
| `presence_penalty` | float | 0.0 | Presence penalty (-2.0 to 2.0) |
| `frequency_penalty` | float | 0.0 | Frequency penalty (-2.0 to 2.0) |

### Chat-Specific

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `messages` | array | required | List of chat messages |

---

## Error Responses

All errors follow this format:

```json
{
  "error": {
    "message": "Error description",
    "type": "error_type",
    "code": "optional_code"
  }
}
```

### Error Types

- `invalid_request_error` (400) - Invalid request parameters
- `model_not_found_error` (404) - Model not found
- `inference_error` (500) - Error during inference
- `internal_error` (500) - Internal server error
- `service_unavailable` (503) - Service unavailable
- `rate_limit_exceeded` (429) - Too many requests

---

## Compatibility

### vLLM Compatibility

This API is compatible with vLLM clients. You can use it as a drop-in replacement:

```python
from vllm import LLM

# Point to Rullur API
llm = LLM(api_base="http://localhost:8000")
```

### SGLang Compatibility

SGLang clients can also use this API:

```python
import sglang as sgl

sgl.set_default_backend(sgl.OpenAI(base_url="http://localhost:8000/v1"))
```

---

## Performance Tuning

### Request Batching

The engine automatically batches requests for optimal throughput. Monitor batching efficiency via `/metrics`:

```bash
curl http://localhost:8000/metrics | jq '.num_requests_running'
```

### Caching

The server uses PagedAttention for efficient KV cache management. Monitor cache usage:

```bash
curl http://localhost:8000/metrics | jq '.gpu_cache_usage'
```

---

## Development

### Building from Source

```bash
cd crates/rullur-api
cargo build --release
```

### Running Tests

```bash
cargo test
```

### Running with Development Logging

```bash
RUST_LOG=debug cargo run --bin rullur-server -- --model llama-2-7b --tokenizer tokenizer.json
```

---

## Architecture

```
┌─────────────────────────────────────────────────┐
│                 HTTP Clients                    │
│   (OpenAI SDK, cURL, Python requests, etc.)     │
└──────────────────┬──────────────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────────────┐
│              Axum HTTP Server                   │
│  ┌───────────────────────────────────────────┐  │
│  │  Routes & Handlers                        │  │
│  │  - /v1/completions                        │  │
│  │  - /v1/chat/completions                   │  │
│  │  - /generate                              │  │
│  │  - /health, /metrics                      │  │
│  └───────────────────────────────────────────┘  │
└──────────────────┬──────────────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────────────┐
│            Inference Engine                     │
│  - Request batching                             │
│  - Token generation                             │
│  - Statistics tracking                          │
└──────────────────┬──────────────────────────────┘
                   │
                   ▼
┌─────────────────────────────────────────────────┐
│         Rullur Core (Model Execution)           │
│  - PagedAttention                               │
│  - GPTQ Quantization                            │
│  - Multi-backend (CPU, CUDA, Metal, Vulkan)     │
└─────────────────────────────────────────────────┘
```

---

## Roadmap

- [ ] WebSocket support for lower latency
- [ ] Authentication & API keys
- [ ] Rate limiting per user
- [ ] Request prioritization
- [ ] Multi-model serving
- [ ] Prometheus metrics export
- [ ] Distributed inference (multi-GPU)
- [ ] Integration with actual Rullur executor

---

## License

Apache 2.0

---

## Support

For issues and questions:
- GitHub Issues: https://github.com/local-llm-net/rullur/rullur/issues
- Documentation: https://docs.rullur.com
