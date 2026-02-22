# API Reference

Complete HTTP API documentation for Rullur.

## Overview

Rullur provides two compatible API interfaces:

- **OpenAI API** - Compatible with OpenAI SDK and clients
- **vLLM API** - Compatible with vLLM Python clients

Both APIs support synchronous and streaming generation.

---

## Endpoints Summary

### OpenAI-Compatible

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/v1/completions` | Text completion |
| POST | `/v1/chat/completions` | Chat completion |
| GET | `/v1/models` | List available models |

### vLLM-Compatible

| Method | Endpoint | Description |
|--------|----------|-------------|
| POST | `/generate` | Text generation |
| GET | `/health` | Health check |
| GET | `/metrics` | Performance metrics |

---

## POST /v1/completions

Generate text completion for a given prompt.

### Request

```json
{
  "model": "llama-2-7b",
  "prompt": "Once upon a time",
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

### Parameters

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `model` | string | Yes | - | Model name |
| `prompt` | string | Yes | - | Input text |
| `max_tokens` | int | No | 16 | Maximum tokens to generate |
| `temperature` | float | No | 1.0 | Sampling temperature (0-2) |
| `top_p` | float | No | 1.0 | Nucleus sampling (0-1) |
| `top_k` | int | No | 0 | Top-k sampling (0=disabled) |
| `n` | int | No | 1 | Number of completions |
| `stream` | bool | No | false | Enable streaming |
| `stop` | array | No | [] | Stop sequences |
| `presence_penalty` | float | No | 0.0 | Presence penalty (-2 to 2) |
| `frequency_penalty` | float | No | 0.0 | Frequency penalty (-2 to 2) |

### Response

```json
{
  "id": "cmpl-abc123",
  "object": "text_completion",
  "created": 1704067200,
  "model": "llama-2-7b",
  "choices": [
    {
      "text": " there was a princess who lived in a castle.",
      "index": 0,
      "finish_reason": "stop"
    }
  ],
  "usage": {
    "prompt_tokens": 5,
    "completion_tokens": 12,
    "total_tokens": 17
  }
}
```

### Example

=== "cURL"

    ```bash
    curl -X POST http://localhost:8000/v1/completions \
      -H "Content-Type: application/json" \
      -d '{
        "model": "llama-2-7b",
        "prompt": "The capital of France is",
        "max_tokens": 20
      }'
    ```

=== "Python"

    ```python
    import requests

    response = requests.post(
        "http://localhost:8000/v1/completions",
        json={
            "model": "llama-2-7b",
            "prompt": "The capital of France is",
            "max_tokens": 20
        }
    )
    print(response.json()["choices"][0]["text"])
    ```

---

## POST /v1/chat/completions

Generate chat completion for a conversation.

### Request

```json
{
  "model": "llama-2-7b",
  "messages": [
    {"role": "system", "content": "You are a helpful assistant."},
    {"role": "user", "content": "What is the capital of France?"}
  ],
  "max_tokens": 100,
  "temperature": 0.7,
  "stream": false
}
```

### Parameters

| Parameter | Type | Required | Default | Description |
|-----------|------|----------|---------|-------------|
| `model` | string | Yes | - | Model name |
| `messages` | array | Yes | - | Conversation messages |
| `max_tokens` | int | No | 16 | Maximum tokens |
| `temperature` | float | No | 1.0 | Sampling temperature |
| `top_p` | float | No | 1.0 | Nucleus sampling |
| `stream` | bool | No | false | Enable streaming |

### Message Format

```json
{
  "role": "system|user|assistant",
  "content": "Message text"
}
```

### Response

```json
{
  "id": "chatcmpl-abc123",
  "object": "chat.completion",
  "created": 1704067200,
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
    "prompt_tokens": 25,
    "completion_tokens": 8,
    "total_tokens": 33
  }
}
```

### Example

=== "cURL"

    ```bash
    curl -X POST http://localhost:8000/v1/chat/completions \
      -H "Content-Type: application/json" \
      -d '{
        "model": "llama-2-7b",
        "messages": [
          {"role": "user", "content": "Hello!"}
        ],
        "max_tokens": 50
      }'
    ```

=== "Python"

    ```python
    import openai

    openai.api_base = "http://localhost:8000/v1"
    openai.api_key = "dummy"

    response = openai.ChatCompletion.create(
        model="llama-2-7b",
        messages=[
            {"role": "user", "content": "Hello!"}
        ],
        max_tokens=50
    )
    print(response.choices[0].message.content)
    ```

---

## GET /v1/models

List available models.

### Response

```json
{
  "data": [
    {
      "id": "llama-2-7b",
      "object": "model",
      "owned_by": "rullur"
    }
  ]
}
```

### Example

```bash
curl http://localhost:8000/v1/models
```

---

## POST /generate

vLLM-compatible generation endpoint.

### Request

```json
{
  "prompt": "What is artificial intelligence?",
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

### Response

```json
{
  "text": "Artificial intelligence (AI) is...",
  "request_id": "optional-id",
  "prompt_tokens": 6,
  "completion_tokens": 100
}
```

### Example

```bash
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{
    "prompt": "What is AI?",
    "sampling_params": {"max_tokens": 50}
  }'
```

---

## GET /health

Check server health status.

### Response

```json
{"status": "ok"}
```

### Example

```bash
curl http://localhost:8000/health
```

---

## GET /metrics

Get performance metrics.

### Response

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

### Metrics Description

| Metric | Description |
|--------|-------------|
| `num_requests_running` | Currently processing |
| `num_requests_waiting` | In queue |
| `num_requests_completed` | Total completed |
| `num_requests_failed` | Total failed |
| `avg_generation_time` | Average time (seconds) |
| `avg_tokens_per_second` | Average throughput |
| `gpu_cache_usage` | KV cache utilization |

### Example

```bash
curl http://localhost:8000/metrics
```

---

## Streaming

Both `/v1/completions` and `/v1/chat/completions` support streaming via Server-Sent Events (SSE).

### Enable Streaming

Set `"stream": true` in your request:

```json
{
  "model": "llama-2-7b",
  "prompt": "Write a story",
  "max_tokens": 100,
  "stream": true
}
```

### SSE Response Format

```
data: {"choices":[{"delta":{"content":"Once"},"index":0}]}

data: {"choices":[{"delta":{"content":" upon"},"index":0}]}

data: {"choices":[{"delta":{"content":" a"},"index":0}]}

data: [DONE]
```

See [Streaming Guide](streaming.md) for detailed examples.

---

## Error Responses

### Error Format

```json
{
  "error": {
    "message": "Error description",
    "type": "error_type",
    "code": null
  }
}
```

### Error Types

| Error Type | HTTP Status | Description |
|------------|-------------|-------------|
| `invalid_request_error` | 400 | Malformed request |
| `model_not_found` | 404 | Model doesn't exist |
| `inference_error` | 500 | Generation failed |
| `internal_error` | 500 | Server error |
| `service_unavailable` | 503 | Server overloaded |
| `rate_limit_exceeded` | 429 | Too many requests |

See [Error Handling](error-handling.md) for details.

---

## Rate Limits

Default rate limits (configurable):

| Limit | Default |
|-------|---------|
| Requests per minute | Unlimited |
| Concurrent requests | Limited by batch size |
| Max tokens per request | 4096 |

---

## CORS

Cross-Origin Resource Sharing is enabled by default. All origins are allowed.

To restrict CORS in production, use a reverse proxy (nginx, caddy).

---

## Authentication

Rullur accepts any API key value for OpenAI SDK compatibility:

```python
openai.api_key = "dummy"  # Required but not validated
```

!!! note "Production Authentication"
    For production, implement authentication via a reverse proxy or API gateway.

---

## Next Steps

- [Streaming](streaming.md) - Real-time token streaming
- [Client Examples](client-examples.md) - Code examples
- [Error Handling](error-handling.md) - Error handling guide
