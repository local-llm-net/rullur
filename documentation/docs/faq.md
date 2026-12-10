# Frequently Asked Questions

Common questions about Rullur.

## General

### What is Rullur?

Rullur is a high-performance LLM inference engine written in Rust. It provides:

- OpenAI-compatible API
- Multi-backend support (CPU, CUDA, ROCm, Metal)
- Production features (batching, streaming, quantization)
- Efficient memory management

### How does Rullur compare to vLLM?

| Feature | Rullur | vLLM |
|---------|--------|------|
| Language | Rust | Python |
| API | OpenAI + vLLM compatible | OpenAI compatible |
| Backends | CPU, CUDA, ROCm, Metal | CUDA |
| Memory | Low overhead | Higher |
| Startup | Fast | Slower |

### What models are supported?

Rullur supports 32 architectures including:

- Llama 2, Llama 3, CodeLlama
- Mistral, Mixtral
- Phi-2, Phi-3
- Gemma
- Qwen
- Falcon
- And many more

See [Supported Models](models/supported-models.md) for the full list.

### Is Rullur production-ready?

Yes, Rullur is designed for production use with:

- Stable API
- Health checks and metrics
- Docker and Kubernetes support
- Production documentation

---

## Installation

### What are the system requirements?

**Minimum:**
- 8 GB RAM
- Modern CPU (AVX2 support)
- Rust 1.70+

**Recommended (GPU):**
- 16+ GB RAM
- NVIDIA GPU with 16+ GB VRAM (CUDA)
- Or AMD GPU with ROCm support
- Or Apple Silicon Mac

### How do I install Rullur?

```bash
# Clone and build
git clone https://github.com/local-llm-net/rullur/rullur.git
cd rullur
cargo build --release

# With GPU support
cargo build --release --features cuda
```

See [Installation](getting-started/installation.md) for details.

### Does Rullur support Windows?

Yes, via WSL2 (Windows Subsystem for Linux). Native Windows support is experimental.

---

## Models

### Where do I download models?

Most models are available on HuggingFace:

```bash
pip install huggingface_hub
huggingface-cli download meta-llama/Llama-2-7b-hf --local-dir ./models/llama-2-7b
```

### What model format should I use?

**SafeTensors** (recommended) - Fastest loading, most secure

```toml
[weights]
format = "safetensors"
```

### How much VRAM do I need?

| Model | FP16 | INT4 |
|-------|------|------|
| 7B | 14 GB | 4 GB |
| 13B | 26 GB | 7 GB |
| 70B | 140 GB | 35 GB |

### Can I run models larger than my VRAM?

Yes, with quantization:

```toml
[quantization]
type = "gptq"
bits = 4
```

Or use CPU backend (slower).

---

## Performance

### How fast is Rullur?

Typical performance for Llama 2 7B:

| Backend | Tokens/sec |
|---------|------------|
| CPU | 5-15 |
| RTX 4090 | 80-120 |
| A100 | 100-150 |

### How do I improve performance?

1. Use GPU backend
2. Enable quantization
3. Optimize batch size
4. Use release builds

See [Performance Tuning](performance/tuning.md).

### Why is my GPU utilization low?

Common causes:
- Small batch size (increase `max_batch_size`)
- Memory bandwidth limited (normal for LLMs)
- CPU preprocessing bottleneck

---

## API

### Is the API compatible with OpenAI?

Yes, Rullur is a drop-in replacement for OpenAI API:

```python
import openai

openai.api_base = "http://localhost:8000/v1"
openai.api_key = "dummy"

response = openai.ChatCompletion.create(
    model="llama-2-7b",
    messages=[{"role": "user", "content": "Hello"}]
)
```

### How do I enable streaming?

Set `stream: true` in your request:

```json
{
  "model": "llama-2-7b",
  "prompt": "Hello",
  "stream": true
}
```

### What endpoints are available?

| Endpoint | Description |
|----------|-------------|
| `POST /v1/completions` | Text completion |
| `POST /v1/chat/completions` | Chat completion |
| `GET /v1/models` | List models |
| `GET /health` | Health check |
| `GET /metrics` | Metrics |

---

## Deployment

### How do I deploy with Docker?

```bash
docker build -t rullur:latest .
docker run -p 8000:8000 -v ./models:/models rullur:latest
```

See [Docker Deployment](deployment/docker.md).

### Can I use Kubernetes?

Yes, Rullur includes Kubernetes manifests:

```bash
kubectl apply -f k8s/
```

See [Kubernetes Deployment](deployment/kubernetes.md).

### How do I scale horizontally?

Run multiple instances behind a load balancer:

```yaml
apiVersion: apps/v1
kind: Deployment
spec:
  replicas: 3
```

---

## Troubleshooting

### Server won't start

Check:
1. Config file exists and is valid
2. Model weights exist
3. Port is not in use
4. GPU drivers installed (if using GPU)

### Out of memory error

Solutions:
1. Use quantization (INT4)
2. Reduce batch size
3. Reduce sequence length
4. Use smaller model

### API returns errors

Check:
1. Request JSON is valid
2. Model name matches config
3. Server is healthy (`/health`)

See [Troubleshooting](troubleshooting.md) for more.

---

## Development

### How do I contribute?

1. Fork the repository
2. Create a feature branch
3. Make changes
4. Submit pull request

### How do I run tests?

```bash
cargo test
```

### How do I add a new model architecture?

See the internal architecture documentation for adding new model support.

---

## Licensing

### What license is Rullur under?

Rullur is open source. Check the LICENSE file in the repository.

### Can I use Rullur commercially?

Yes, subject to the license terms.

---

## Getting Help

### Where do I report bugs?

GitHub Issues: https://github.com/local-llm-net/rullur/rullur/issues

### Where do I ask questions?

- GitHub Discussions
- Documentation (this site)

### How do I get support?

- Open a GitHub issue
- Check documentation
- Join community discussions
