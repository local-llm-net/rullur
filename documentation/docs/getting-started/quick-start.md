# Quick Start

Get Rullur running in 5 minutes. This guide walks you through building the CLI, downloading a model, running inference, and starting an OpenAI-compatible API server.

---

## Step 1: Build Rullur

Clone the repository and build the unified CLI binary:

```bash
git clone https://github.com/local-llm-net/rullur/rullur.git
cd rullur
cargo build --release --package rullur-cli
```

!!! note "macOS users"
    You need `cmake` installed for the distributed crate to compile:
    ```bash
    brew install cmake
    ```

The compiled binary will be at `./target/release/rullur`. You can either run it directly from there or copy it somewhere on your `PATH`:

```bash
# Option A: run directly
./target/release/rullur --help

# Option B: add to PATH
cp ./target/release/rullur /usr/local/bin/
rullur --help
```

You should see:

```
Rullur - High-performance LLM inference engine

Usage: rullur <COMMAND>

Commands:
  download   Download models from HuggingFace Hub
  run        Run text generation inference
  serve      Start the HTTP API server (OpenAI/vLLM compatible)
  convert    Convert model formats to .rullur
  info       Show .rullur file information
  validate   Validate .rullur file integrity
  benchmark  Benchmark loading performance
  help       Print this message or the help of the given subcommand(s)
```

---

## Step 2: Download a Model

Rullur has a built-in model downloader. No need for `pip install` or `huggingface-cli` -- just specify a HuggingFace model ID:

```bash
rullur download HuggingFaceTB/SmolLM2-135M
```

Expected output:

```
Downloading HuggingFaceTB/SmolLM2-135M...
Destination: /Users/<you>/.cache/rullur/models/SmolLM2-135M
Downloading config.json... done
Downloading tokenizer.json... done
Downloading model.safetensors... done
Download complete: SmolLM2-135M (270 MB)
```

Models are saved to `~/.cache/rullur/models/<model_name>` by default. You can override this with the `--output` flag:

```bash
rullur download HuggingFaceTB/SmolLM2-135M --output ./my-models/smollm2
```

!!! tip "List recommended test models"
    Run `rullur download --list` to see a curated list of small models suitable for testing on CPU.

---

## Step 3: Run Inference

Generate text directly from the command line:

```bash
rullur run \
    --model ~/.cache/rullur/models/SmolLM2-135M \
    --prompt "The future of AI is" \
    --max-tokens 50
```

Expected output:

```
Loading model from /Users/<you>/.cache/rullur/models/SmolLM2-135M...
Using backend: cpu
Model loaded in 1.2s

The future of AI is shaped by the choices we make today. From healthcare
to education, these systems will transform how we work, learn, and
communicate with one another...

Generated 50 tokens in 3.4s (14.7 tokens/sec)
```

### Generation options

| Flag | Default | Description |
|------|---------|-------------|
| `--model`, `-m` | (required) | Path to model directory |
| `--prompt`, `-p` | `"Hello, I am"` | Input prompt |
| `--max-tokens`, `-n` | `50` | Maximum tokens to generate |
| `--temperature`, `-t` | `0.7` | Sampling temperature (0 = greedy) |
| `--top-p` | `0.9` | Top-p (nucleus) sampling threshold |
| `--verbose`, `-v` | off | Show detailed timing and memory info |

---

## Step 4: Start the API Server

Rullur includes an OpenAI-compatible HTTP server. Start it with a single command:

```bash
rullur serve --port 8000
```

Expected output:

```
Starting Rullur inference server...
Backend: auto (detected: cpu)
Listening on http://0.0.0.0:8000

Endpoints:
  POST /v1/completions        Text completion
  POST /v1/chat/completions   Chat completion
  GET  /v1/models             List loaded models
  GET  /health                Health check
  GET  /metrics               Performance metrics
```

### Server options

| Flag | Default | Description |
|------|---------|-------------|
| `--host` | `0.0.0.0` | Host to bind to |
| `--port` | `8000` | Port to bind to |
| `--backend` | `auto` | Backend: `cpu`, `cuda`, `metal`, or `auto` |
| `--config`, `-c` | none | Path to model configuration file |
| `--model` | `rullur` | Model name reported in API responses |
| `--log-level` | `info` | Log level: `debug`, `info`, `warn`, `error` |
| `--no-cors` | off | Disable CORS headers |

---

## Step 5: Make API Requests

With the server running, make requests using any OpenAI-compatible client.

### Text completion

=== "cURL"

    ```bash
    curl -s http://localhost:8000/v1/completions \
      -H "Content-Type: application/json" \
      -d '{
        "model": "rullur",
        "prompt": "The capital of France is",
        "max_tokens": 20
      }'
    ```

=== "Python (requests)"

    ```python
    import requests

    response = requests.post(
        "http://localhost:8000/v1/completions",
        json={
            "model": "rullur",
            "prompt": "The capital of France is",
            "max_tokens": 20,
        },
    )
    print(response.json()["choices"][0]["text"])
    ```

=== "OpenAI SDK"

    ```python
    from openai import OpenAI

    client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")

    response = client.completions.create(
        model="rullur",
        prompt="The capital of France is",
        max_tokens=20,
    )
    print(response.choices[0].text)
    ```

Expected response:

```json
{
  "id": "cmpl-abc123",
  "object": "text_completion",
  "created": 1704067200,
  "model": "rullur",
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

### Chat completion

=== "cURL"

    ```bash
    curl -s http://localhost:8000/v1/chat/completions \
      -H "Content-Type: application/json" \
      -d '{
        "model": "rullur",
        "messages": [
          {"role": "user", "content": "Explain LLM inference in one sentence."}
        ],
        "max_tokens": 50
      }'
    ```

=== "OpenAI SDK"

    ```python
    from openai import OpenAI

    client = OpenAI(base_url="http://localhost:8000/v1", api_key="not-needed")

    response = client.chat.completions.create(
        model="rullur",
        messages=[
            {"role": "user", "content": "Explain LLM inference in one sentence."}
        ],
        max_tokens=50,
    )
    print(response.choices[0].message.content)
    ```

---

## API Endpoints Reference

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/v1/completions` | POST | Text completion |
| `/v1/chat/completions` | POST | Chat completion |
| `/v1/models` | GET | List available models |
| `/health` | GET | Health check |
| `/metrics` | GET | Performance metrics |

---

## Next Steps

- [Installation](installation.md) -- Platform-specific build instructions and GPU setup
- [CLI Reference](../user-guide/cli.md) -- Full documentation for all CLI commands
- [API Reference](../user-guide/api-reference.md) -- Complete HTTP API documentation
- [Model Management](../user-guide/model-management.md) -- Downloading, converting, and managing models
- [Serving Guide](../user-guide/serving-models.md) -- Production deployment and configuration
- [Deployment](../deployment/docker.md) -- Deploy with Docker and Kubernetes

!!! tip "Performance"
    For best performance, use a GPU backend (`--features cuda`, `--features metal`, or `--features rocm`) and enable quantization for larger models. See the [Installation](installation.md) guide for GPU build instructions.
