# Serving Models

This guide covers deploying Rullur as an HTTP API server using the `rullur serve` command. The server exposes OpenAI-compatible and vLLM-compatible endpoints for integration with existing tooling and client libraries.

---

## Quick Start

Start the server with default settings:

```bash
rullur serve
```

This binds to `0.0.0.0:8000` in placeholder mode (no model loaded). To load a model, provide a configuration file:

```bash
rullur serve -c ./examples/configs/model_config.toml
```

Verify the server is running:

```bash
curl http://localhost:8000/health
```

---

## Configuration Options

All configuration is passed as command-line flags to `rullur serve`.

| Flag | Type | Default | Description |
|------|------|---------|-------------|
| `--host` | string | `0.0.0.0` | Network interface to bind to |
| `--port` | integer | `8000` | TCP port to listen on |
| `--backend` | string | `auto` | Compute backend for inference |
| `--config` / `-c` | path | *none* | Path to model configuration TOML file |
| `--log-level` | string | `info` | Logging verbosity (`trace`, `debug`, `info`, `warn`, `error`) |
| `--model` | string | `rullur` | Model name returned in API responses |
| `--no-cors` | flag | `false` | Disable CORS headers |

### Model Configuration File

When `--config` is provided, the server loads the model according to the TOML configuration. A minimal example:

```toml
[model]
name = "llama-2-7b"
architecture = "llama"

[weights]
path = "./models/llama-2-7b"
format = "safetensors"

[tokenizer]
path = "./models/llama-2-7b/tokenizer.json"

[server]
host = "0.0.0.0"
port = 8000
enable_cors = true
```

When `--config` is not provided, the server runs in placeholder mode, which is useful for testing the API structure and connectivity without loading a model.

---

## Backend Selection

The `--backend` flag controls which compute backend is used for inference.

| Backend | Flag Value | When to Use |
|---------|-----------|-------------|
| Auto-detect | `auto` | Default. Tries CUDA, then Metal, then falls back to CPU. |
| CPU | `cpu` | No GPU available, or for testing. Works everywhere. |
| CUDA | `cuda` | NVIDIA GPUs. Requires Rullur built with the `cuda` feature. |
| Metal | `metal` | Apple Silicon (M1/M2/M3/M4). Requires macOS and the `metal` feature. |

Examples:

```bash
# Auto-detect the best available backend
rullur serve -c ./config.toml

# Force CPU backend
rullur serve -c ./config.toml --backend cpu

# Use CUDA explicitly
rullur serve -c ./config.toml --backend cuda
```

The `auto` backend probes for CUDA first. If no CUDA device is found, it checks for Metal support on macOS. If neither is available, it falls back to the CPU backend.

---

## API Endpoints

The server provides both OpenAI-compatible and vLLM-compatible endpoints.

### Endpoint Summary

| Method | Path | Compatibility | Description |
|--------|------|--------------|-------------|
| `POST` | `/v1/completions` | OpenAI | Text completion |
| `POST` | `/v1/chat/completions` | OpenAI | Chat completion |
| `GET` | `/v1/models` | OpenAI | List available models |
| `POST` | `/generate` | vLLM | Text generation |
| `GET` | `/health` | Standard | Health check |
| `GET` | `/metrics` | Standard | Performance metrics |

### POST /v1/completions

Generate a text completion from a prompt.

```bash
curl http://localhost:8000/v1/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "llama-2-7b",
        "prompt": "The meaning of life is",
        "max_tokens": 100,
        "temperature": 0.7,
        "top_p": 0.9
    }'
```

Response:

```json
{
    "id": "cmpl-abc123",
    "object": "text_completion",
    "model": "llama-2-7b",
    "choices": [
        {
            "text": "to find happiness and fulfillment...",
            "index": 0,
            "finish_reason": "stop"
        }
    ],
    "usage": {
        "prompt_tokens": 6,
        "completion_tokens": 42,
        "total_tokens": 48
    }
}
```

### POST /v1/chat/completions

Generate a chat completion from a list of messages. The server auto-detects the appropriate chat template based on the model name.

```bash
curl http://localhost:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    -d '{
        "model": "llama-2-7b",
        "messages": [
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": "What is Rust?"}
        ],
        "max_tokens": 150,
        "temperature": 0.7
    }'
```

Response:

```json
{
    "id": "chatcmpl-xyz789",
    "object": "chat.completion",
    "model": "llama-2-7b",
    "choices": [
        {
            "index": 0,
            "message": {
                "role": "assistant",
                "content": "Rust is a systems programming language..."
            },
            "finish_reason": "stop"
        }
    ],
    "usage": {
        "prompt_tokens": 24,
        "completion_tokens": 87,
        "total_tokens": 111
    }
}
```

### GET /v1/models

List models available on the server.

```bash
curl http://localhost:8000/v1/models
```

Response:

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

### POST /generate

vLLM-compatible generation endpoint.

```bash
curl http://localhost:8000/generate \
    -H "Content-Type: application/json" \
    -d '{
        "prompt": "Explain transformers in simple terms:",
        "max_tokens": 100,
        "temperature": 0.5
    }'
```

### GET /health

Returns server health status. Use this for load balancer health checks.

```bash
curl http://localhost:8000/health
```

### GET /metrics

Returns performance metrics including request counts, token throughput, and latency statistics.

```bash
curl http://localhost:8000/metrics
```

---

## OpenAI SDK Compatibility

Because the server implements the OpenAI API format, you can use the official OpenAI Python library by pointing it at your local server:

```python
from openai import OpenAI

client = OpenAI(
    base_url="http://localhost:8000/v1",
    api_key="not-needed",  # Rullur does not require an API key
)

# Chat completion
response = client.chat.completions.create(
    model="llama-2-7b",
    messages=[
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Write a haiku about Rust."},
    ],
    max_tokens=50,
    temperature=0.8,
)

print(response.choices[0].message.content)
```

```python
# Text completion
response = client.completions.create(
    model="llama-2-7b",
    prompt="The Rust programming language is",
    max_tokens=100,
    temperature=0.7,
)

print(response.choices[0].text)
```

This compatibility extends to any tool or library that targets the OpenAI API, including LangChain, LlamaIndex, and similar frameworks. Set the base URL to `http://<host>:<port>/v1`.

---

## Streaming

The server supports Server-Sent Events (SSE) streaming for both completion and chat endpoints. Add `"stream": true` to your request:

```bash
curl http://localhost:8000/v1/chat/completions \
    -H "Content-Type: application/json" \
    --no-buffer \
    -d '{
        "model": "llama-2-7b",
        "messages": [
            {"role": "user", "content": "Tell me a story."}
        ],
        "max_tokens": 200,
        "stream": true
    }'
```

Each event is delivered as a line prefixed with `data: ` followed by a JSON object. The final event is `data: [DONE]`.

With the OpenAI Python SDK:

```python
stream = client.chat.completions.create(
    model="llama-2-7b",
    messages=[{"role": "user", "content": "Count to 10."}],
    stream=True,
)

for chunk in stream:
    if chunk.choices[0].delta.content:
        print(chunk.choices[0].delta.content, end="", flush=True)
print()
```

---

## CORS Configuration

By default, CORS headers are enabled on all responses, allowing browser-based clients to connect to the server from any origin. This is convenient for development.

To disable CORS (for example, when the server is behind a reverse proxy that handles CORS):

```bash
rullur serve -c ./config.toml --no-cors
```

---

## Production Considerations

### systemd Service

Create a systemd unit file to run Rullur as a managed service:

```ini
[Unit]
Description=Rullur LLM Inference Server
After=network.target

[Service]
Type=simple
User=rullur
WorkingDirectory=/opt/rullur
ExecStart=/usr/local/bin/rullur serve \
    -c /opt/rullur/config.toml \
    --host 127.0.0.1 \
    --port 8000 \
    --log-level warn
Restart=on-failure
RestartSec=5
LimitNOFILE=65536

[Install]
WantedBy=multi-user.target
```

Enable and start the service:

```bash
sudo systemctl enable rullur
sudo systemctl start rullur
```

### Reverse Proxy with nginx

Place Rullur behind nginx for TLS termination, rate limiting, and load balancing:

```nginx
upstream rullur_backend {
    server 127.0.0.1:8000;
}

server {
    listen 443 ssl;
    server_name llm.example.com;

    ssl_certificate     /etc/ssl/certs/llm.example.com.pem;
    ssl_certificate_key /etc/ssl/private/llm.example.com.key;

    location / {
        proxy_pass http://rullur_backend;
        proxy_set_header Host $host;
        proxy_set_header X-Real-IP $remote_addr;
        proxy_set_header X-Forwarded-For $proxy_add_x_forwarded_for;
        proxy_set_header X-Forwarded-Proto $scheme;

        # SSE streaming support
        proxy_buffering off;
        proxy_cache off;
        proxy_read_timeout 300s;
    }

    location /health {
        proxy_pass http://rullur_backend/health;
    }
}
```

When using a reverse proxy, disable CORS on Rullur and handle it at the proxy level:

```bash
rullur serve -c ./config.toml --host 127.0.0.1 --no-cors
```

### Log Levels

Choose the appropriate log level for your environment:

| Level | Use Case |
|-------|----------|
| `error` | Production. Only log failures. |
| `warn` | Production. Log warnings and errors. |
| `info` | Default. Log request summaries and startup info. |
| `debug` | Development. Includes HTTP request/response details. |
| `trace` | Debugging. Maximum verbosity, including internal engine state. |

```bash
# Quiet production logging
rullur serve -c ./config.toml --log-level warn

# Verbose debugging
rullur serve -c ./config.toml --log-level trace
```

### Binding to Localhost

In production behind a reverse proxy, bind to `127.0.0.1` instead of `0.0.0.0` to prevent direct external access:

```bash
rullur serve -c ./config.toml --host 127.0.0.1
```

---

## Next Steps

- [CLI Reference](cli.md) -- Full reference for all `rullur` subcommands
- [Running Inference](running-inference.md) -- Local command-line inference
- [API Reference](api-reference.md) -- Detailed API documentation
- [Streaming](streaming.md) -- In-depth streaming guide
- [Client Examples](client-examples.md) -- Code samples for multiple languages
