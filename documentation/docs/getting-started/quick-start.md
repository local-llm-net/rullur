# Quick Start

Get Rullur running in 5 minutes.

## Step 1: Build Rullur

```bash
# Clone the repository
git clone https://github.com/rullur/rullur.git
cd rullur

# Build with jemalloc (recommended)
cargo build --release --package rullur-api
```

## Step 2: Download a Model

Download a model from HuggingFace:

```bash
# Install huggingface-cli
pip install huggingface_hub

# Download Llama-2-7B (requires HF account and model access)
huggingface-cli download meta-llama/Llama-2-7b-hf \
    --local-dir ./models/llama-2-7b
```

Or use a smaller model for testing:

```bash
# Download TinyLlama for quick testing
huggingface-cli download TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
    --local-dir ./models/tinyllama
```

## Step 3: Create Configuration

Create a `config.toml` file:

```toml
[model]
name = "llama-2-7b"
architecture = "llama"
size = "7b"

[weights]
path = "./models/llama-2-7b"
format = "safetensors"

[tokenizer]
path = "./models/llama-2-7b/tokenizer.json"

[runtime]
backend = "auto"
max_batch_size = 8
max_seq_len = 2048

[server]
host = "0.0.0.0"
port = 8000
```

## Step 4: Start the Server

```bash
cargo run --release --bin rullur-server -- --config config.toml
```

You should see:

```
[INFO] Loading model: llama-2-7b
[INFO] Using backend: cpu
[INFO] Server listening on 0.0.0.0:8000
```

## Step 5: Make a Request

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

=== "OpenAI SDK"

    ```python
    import openai

    openai.api_base = "http://localhost:8000/v1"
    openai.api_key = "dummy"

    response = openai.Completion.create(
        model="llama-2-7b",
        prompt="The capital of France is",
        max_tokens=20
    )
    print(response.choices[0].text)
    ```

---

## Expected Response

```json
{
  "id": "cmpl-abc123",
  "object": "text_completion",
  "created": 1704067200,
  "model": "llama-2-7b",
  "choices": [
    {
      "text": " Paris. Paris is one of the most visited cities",
      "index": 0,
      "finish_reason": "length"
    }
  ],
  "usage": {
    "prompt_tokens": 6,
    "completion_tokens": 20,
    "total_tokens": 26
  }
}
```

---

## Quick Reference

| Endpoint | Description |
|----------|-------------|
| `POST /v1/completions` | Text completion |
| `POST /v1/chat/completions` | Chat completion |
| `GET /v1/models` | List models |
| `GET /health` | Health check |
| `GET /metrics` | Performance metrics |

---

## Next Steps

- [Configuration](configuration.md) - Learn about all configuration options
- [API Reference](../user-guide/api-reference.md) - Full API documentation
- [Deployment](../deployment/docker.md) - Deploy with Docker

!!! tip "Performance"
    For best performance, use a GPU backend (CUDA, ROCm, or Metal) and enable quantization for larger models.
