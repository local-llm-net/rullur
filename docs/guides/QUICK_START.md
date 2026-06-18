# Rullur Quick Start Guide

This guide will help you get started with the Rullur HTTP API server for serving LLM inference.

---

## 📋 Prerequisites

- Rust 1.70+ installed
- Model weights in SafeTensors format (or .rullur format)
- HuggingFace tokenizer file (tokenizer.json)
- (Optional) CUDA-capable GPU for GPU acceleration

---

## 🚀 Quick Start (3 Steps)

### Step 1: Clone and Build

```bash
# Clone the repository
cd /path/to/rullur

# Build the API server
cargo build --release --package rullur-api

# Or with CUDA support
cargo build --release --package rullur-api --features cuda
```

### Step 2: Create Configuration File

Create a `my_model.toml` configuration file:

```toml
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
backend = "auto"  # or "cpu" / "cuda"
max_batch_size = 8
max_seq_len = 2048
use_kv_cache = true

[server]
host = "0.0.0.0"
port = 8000
enable_cors = true
log_level = "info"

[generation]
default_max_tokens = 512
default_temperature = 0.7
default_top_p = 0.9
default_top_k = 50
stop_token_ids = [2]
```

### Step 3: Start the Server

```bash
# Start server with your model
cargo run --release --bin rullur-server -- --config my_model.toml

# Or if already built:
./target/release/rullur-server --config my_model.toml
```

Expected output:
```
Loading model from config: my_model.toml
Model metadata: Llama architecture, 32 layers, 4096 hidden size
Loading weights from: /path/to/llama-2-7b.safetensors
Loaded 291 weight tensors
Initializing backend: Auto
Building compute graph...
Creating inference session...
✓ Model loaded successfully!
🚀 Rullur API server starting on 0.0.0.0:8000
📝 Model: llama-2-7b
📚 Endpoints:
   OpenAI-compatible:
     POST /v1/completions
     POST /v1/chat/completions
     GET  /v1/models
   vLLM-compatible:
     POST /generate
     GET  /health
     GET  /metrics
```

---

## 📡 Test the API

### Using cURL

```bash
# Test completion
curl -X POST http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama-2-7b",
    "prompt": "The capital of France is",
    "max_tokens": 20
  }'

# Test chat
curl -X POST http://localhost:8000/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama-2-7b",
    "messages": [
      {"role": "user", "content": "Hello! How are you?"}
    ],
    "max_tokens": 50
  }'

# Test streaming
curl -X POST http://localhost:8000/v1/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "llama-2-7b",
    "prompt": "Write a haiku about programming:",
    "max_tokens": 50,
    "stream": true
  }' \
  --no-buffer
```

### Using Python (OpenAI SDK)

```python
import openai

# Configure to use Rullur
openai.api_base = "http://localhost:8000/v1"
openai.api_key = "dummy"  # Not required but library needs it

# Completion
response = openai.Completion.create(
    model="llama-2-7b",
    prompt="Once upon a time",
    max_tokens=50
)
print(response.choices[0].text)

# Chat
response = openai.ChatCompletion.create(
    model="llama-2-7b",
    messages=[
        {"role": "user", "content": "Tell me a joke"}
    ],
    max_tokens=100
)
print(response.choices[0].message.content)

# Streaming
for chunk in openai.Completion.create(
    model="llama-2-7b",
    prompt="Write a story",
    max_tokens=200,
    stream=True
):
    print(chunk.choices[0].text, end="", flush=True)
```

---

## 🎯 Supported Models

### Out-of-the-Box Presets

```toml
[model]
architecture = "llama"
size = "7b"   # LLaMA-2 7B
# OR
size = "13b"  # LLaMA-2 13B
# OR
size = "70b"  # LLaMA-2 70B
```

### Custom Models

```toml
[model]
architecture = "llama"
size = "custom"

[model.params]
num_layers = 32
hidden_size = 4096
intermediate_size = 11008
num_heads = 32
num_kv_heads = 32
vocab_size = 32000
max_seq_len = 4096
rope_theta = 10000.0
rms_norm_eps = 1e-5
```

### Architectures

- ✅ **LLaMA** - Fully supported (7B, 13B, 70B presets)
- 🔄 **Mistral** - Architecture defined, presets TBD
- 🔄 **Mixtral** - Architecture defined (MoE)
- 🔄 **Phi** - Architecture defined
- 🔄 **Gemma** - Architecture defined
- 🔄 **Qwen** - Architecture defined

---

## 🔧 Configuration Options

### Backend Selection

```toml
[runtime]
backend = "auto"  # Try CUDA, fallback to CPU
# backend = "cpu"   # Force CPU
# backend = "cuda"  # Force CUDA (requires --features cuda)
```

### Weight Formats

```toml
[weights]
format = "safetensors"  # HuggingFace SafeTensors
# format = "rullur"      # Native format (standard)
# format = "rullur_mmap" # Native format (zero-copy)
```

### Server Settings

```toml
[server]
host = "0.0.0.0"      # Bind to all interfaces
# host = "127.0.0.1"  # Localhost only
port = 8000
enable_cors = true    # Allow cross-origin requests
log_level = "info"    # trace | debug | info | warn | error
```

### Generation Defaults

```toml
[generation]
default_max_tokens = 512      # Max tokens per request
default_temperature = 0.7     # Sampling temperature
default_top_p = 0.9          # Nucleus sampling
default_top_k = 50           # Top-k sampling
stop_token_ids = [2]         # EOS token IDs
```

---

## 🐛 Troubleshooting

### "Failed to load tokenizer"

**Problem:** Tokenizer file not found or invalid format

**Solution:**
```bash
# Ensure tokenizer.json exists and is valid HuggingFace format
ls -lh /path/to/tokenizer.json

# Download from HuggingFace if needed
wget https://huggingface.co/meta-llama/Llama-2-7b-hf/resolve/main/tokenizer.json
```

### "Failed to load SafeTensors"

**Problem:** Weight file not found or corrupted

**Solution:**
```bash
# Check file exists and has reasonable size
ls -lh /path/to/model.safetensors

# For LLaMA-2 7B, should be ~13GB
# For LLaMA-2 13B, should be ~26GB
# For LLaMA-2 70B, should be ~140GB
```

### "Out of memory"

**Problem:** Model too large for available RAM/VRAM

**Solutions:**
```bash
# 1. Use smaller model
# 2. Enable quantization (TBD)
# 3. Use CPU with swap (slow but works)
# 4. Get more RAM/VRAM
```

### "CUDA backend not available"

**Problem:** Trying to use CUDA without compilation support

**Solution:**
```bash
# Rebuild with CUDA feature
cargo build --release --package rullur-api --features cuda

# Or change config to use CPU
[runtime]
backend = "cpu"
```

---

## 📚 Additional Resources

- **Full Documentation:** See `MODEL_LOADING_COMPLETE.md`
- **HTTP API Documentation:** See `HTTP_API_INTEGRATION_COMPLETE.md`
- **Example Config:** See `examples/configs/model_config.toml`
- **Architecture Details:** See `BACKEND_ROADMAP.md`

---

## 💡 Tips

### Faster Loading

Use `.rullur` format with memory mapping:
```toml
[weights]
path = "/path/to/model.rullur"
format = "rullur_mmap"  # Zero-copy loading
```

### Development Mode

Run without a model for API development:
```bash
cargo run --bin rullur-server
# Runs in placeholder mode - no model loaded
# API works but returns dummy responses
```

### Production Deployment

```bash
# 1. Build release binary
cargo build --release --package rullur-api --features cuda

# 2. Copy binary and config
cp target/release/rullur-server /opt/rullur/
cp my_model.toml /opt/rullur/config.toml

# 3. Run as service
/opt/rullur/rullur-server --config /opt/rullur/config.toml
```

### Monitoring

```bash
# Check health
curl http://localhost:8000/health

# Get metrics
curl http://localhost:8000/metrics

# Watch logs
RUST_LOG=debug cargo run --bin rullur-server -- --config my_model.toml
```

---

## 🎉 Success!

You now have a running LLM inference server compatible with:
- ✅ OpenAI API
- ✅ vLLM API
- ✅ SGLang API

Next steps:
1. Try different prompts
2. Experiment with generation parameters
3. Integrate with your application
4. Deploy to production

Happy inferencing! 🚀
