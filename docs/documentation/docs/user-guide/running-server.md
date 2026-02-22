# Running the Server

This guide covers starting and configuring the Rullur server.

## Basic Usage

### Start with Config File

The recommended way to start the server:

```bash
cargo run --release --bin rullur-server -- --config config.toml
```

### Start with CLI Arguments

For quick testing:

```bash
cargo run --release --bin rullur-server -- \
    --model llama-2-7b \
    --tokenizer /path/to/tokenizer.json \
    --host 0.0.0.0 \
    --port 8000
```

---

## CLI Options

| Option | Short | Description | Default |
|--------|-------|-------------|---------|
| `--config` | `-c` | Configuration file path | - |
| `--host` | `-h` | Server bind address | `0.0.0.0` |
| `--port` | `-p` | Server port | `8000` |
| `--model` | `-m` | Model name | required |
| `--tokenizer` | `-t` | Tokenizer path | required |
| `--backend` | `-b` | Backend selection | `auto` |
| `--log-level` | `-l` | Log level | `info` |
| `--help` | | Print help | - |

### Examples

```bash
# CPU only
cargo run --release --bin rullur-server -- \
    --config config.toml \
    --backend cpu

# CUDA backend
cargo run --release --bin rullur-server --features cuda -- \
    --config config.toml \
    --backend cuda

# Debug logging
cargo run --release --bin rullur-server -- \
    --config config.toml \
    --log-level debug

# Custom port
cargo run --release --bin rullur-server -- \
    --config config.toml \
    --port 9000
```

---

## Backend Selection

Rullur supports multiple compute backends:

| Backend | Description | Flag |
|---------|-------------|------|
| `auto` | Auto-detect best available | `--backend auto` |
| `cpu` | CPU with SIMD optimizations | `--backend cpu` |
| `cuda` | NVIDIA GPU (requires feature) | `--backend cuda` |
| `rocm` | AMD GPU (requires feature) | `--backend rocm` |
| `metal` | Apple Silicon (requires feature) | `--backend metal` |
| `vulkan` | Cross-platform GPU | `--backend vulkan` |

### Building with GPU Support

```bash
# NVIDIA CUDA
cargo build --release --features cuda

# AMD ROCm
cargo build --release --features rocm

# Apple Metal
cargo build --release --features metal

# Vulkan
cargo build --release --features vulkan
```

---

## Log Levels

Control verbosity with `--log-level`:

| Level | Description |
|-------|-------------|
| `error` | Errors only |
| `warn` | Warnings and errors |
| `info` | General information (default) |
| `debug` | Detailed debugging |
| `trace` | Very verbose |

### Example Output

**Info level (default):**
```
[INFO] Loading model: llama-2-7b
[INFO] Using backend: cuda
[INFO] Server listening on 0.0.0.0:8000
[INFO] Ready to accept requests
```

**Debug level:**
```
[DEBUG] Parsing configuration file
[DEBUG] Loading tokenizer from /path/to/tokenizer.json
[DEBUG] Initializing CUDA backend
[DEBUG] Allocated 4GB GPU memory
[INFO] Loading model: llama-2-7b
[DEBUG] Loading layer 1/32
...
```

---

## Environment Variables

Override configuration with environment variables:

| Variable | Description |
|----------|-------------|
| `RULLUR_CONFIG` | Path to config file |
| `RULLUR_HOST` | Server host |
| `RULLUR_PORT` | Server port |
| `RULLUR_BACKEND` | Backend selection |
| `RULLUR_LOG_LEVEL` | Log level |
| `RUST_LOG` | Rust logging configuration |

### Example

```bash
RULLUR_PORT=9000 RULLUR_LOG_LEVEL=debug \
  cargo run --release --bin rullur-server -- --config config.toml
```

---

## Server Endpoints

Once running, the server exposes:

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/v1/completions` | POST | Text completion |
| `/v1/chat/completions` | POST | Chat completion |
| `/v1/models` | GET | List models |
| `/generate` | POST | vLLM-style generation |
| `/health` | GET | Health check |
| `/metrics` | GET | Performance metrics |

### Verify Server is Running

```bash
# Health check
curl http://localhost:8000/health
# {"status": "ok"}

# List models
curl http://localhost:8000/v1/models
# {"data": [{"id": "llama-2-7b", ...}]}
```

---

## Production Deployment

### Systemd Service

Create `/etc/systemd/system/rullur.service`:

```ini
[Unit]
Description=Rullur Inference Server
After=network.target

[Service]
Type=simple
User=rullur
WorkingDirectory=/opt/rullur
ExecStart=/opt/rullur/target/release/rullur-server --config /opt/rullur/config.toml
Restart=always
RestartSec=5
Environment=RUST_LOG=info

[Install]
WantedBy=multi-user.target
```

```bash
sudo systemctl enable rullur
sudo systemctl start rullur
sudo systemctl status rullur
```

### Docker

See [Docker Deployment](../deployment/docker.md) for containerized deployment.

---

## Performance Tips

1. **Use release builds** - Always use `--release` flag
2. **Choose appropriate backend** - GPU is much faster than CPU
3. **Tune batch size** - Higher batch size = better throughput
4. **Set max_seq_len** - Lower values use less memory
5. **Enable quantization** - Reduces memory, may improve speed

---

## Troubleshooting

### Server won't start

```bash
# Check if port is in use
lsof -i :8000

# Check config file syntax
cat config.toml | toml-lint  # if available
```

### Out of memory

```bash
# Reduce batch size
[runtime]
max_batch_size = 4

# Reduce sequence length
max_seq_len = 1024
```

### CUDA not detected

```bash
# Verify CUDA installation
nvcc --version
nvidia-smi

# Rebuild with CUDA feature
cargo build --release --features cuda
```

---

## Next Steps

- [Model Management](model-management.md) - Load and manage models
- [API Reference](api-reference.md) - Full API documentation
- [Deployment](../deployment/index.md) - Production deployment
