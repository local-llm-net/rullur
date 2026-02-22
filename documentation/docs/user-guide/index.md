# User Guide

This section covers day-to-day usage of Rullur for running inference workloads.

## Overview

Once you've completed the [Getting Started](../getting-started/index.md) guide, this section helps you:

- Run and configure the server
- Manage models and weights
- Use the API effectively
- Handle streaming responses
- Debug common issues

## Guides

| Guide | Description |
|-------|-------------|
| [Running the Server](running-server.md) | Server CLI options and startup |
| [Model Management](model-management.md) | Loading and switching models |
| [API Reference](api-reference.md) | Full HTTP API documentation |
| [Streaming](streaming.md) | Real-time token streaming |
| [Client Examples](client-examples.md) | Python, cURL, JavaScript code |
| [Error Handling](error-handling.md) | Error codes and troubleshooting |

## Quick Reference

### Start Server

```bash
cargo run --release --bin rullur-server -- --config config.toml
```

### Make Request

```bash
curl -X POST http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{"model": "llama-2-7b", "prompt": "Hello", "max_tokens": 20}'
```

### Check Health

```bash
curl http://localhost:8000/health
```

## API Compatibility

Rullur provides two compatible APIs:

### OpenAI API

Drop-in replacement for OpenAI SDK:

```python
import openai

openai.api_base = "http://localhost:8000/v1"
openai.api_key = "dummy"

response = openai.ChatCompletion.create(
    model="llama-2-7b",
    messages=[{"role": "user", "content": "Hello"}]
)
```

### vLLM API

Compatible with vLLM clients:

```bash
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Hello", "max_tokens": 20}'
```

## Next Steps

- Start with [Running the Server](running-server.md)
- Learn about [Model Management](model-management.md)
- Explore the [API Reference](api-reference.md)
