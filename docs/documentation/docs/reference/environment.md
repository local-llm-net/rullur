# Environment Variables

Complete reference for Rullur environment variables.

## Rullur Variables

### Server Configuration

| Variable | Description | Default | Example |
|----------|-------------|---------|---------|
| `RULLUR_CONFIG` | Path to config file | - | `/etc/rullur/config.toml` |
| `RULLUR_HOST` | Server bind address | `0.0.0.0` | `127.0.0.1` |
| `RULLUR_PORT` | Server port | `8000` | `9000` |
| `RULLUR_LOG_LEVEL` | Log level | `info` | `debug` |

### Runtime Configuration

| Variable | Description | Default | Example |
|----------|-------------|---------|---------|
| `RULLUR_BACKEND` | Backend selection | `auto` | `cuda` |
| `RULLUR_THREADS` | CPU threads | auto | `8` |
| `RULLUR_MAX_BATCH` | Max batch size | `8` | `16` |
| `RULLUR_MAX_SEQ` | Max sequence length | `2048` | `4096` |

### Usage

```bash
# Single variable
RULLUR_PORT=9000 rullur-server --config config.toml

# Multiple variables
RULLUR_PORT=9000 \
RULLUR_LOG_LEVEL=debug \
RULLUR_BACKEND=cuda \
  rullur-server --config config.toml

# Export for session
export RULLUR_LOG_LEVEL=debug
rullur-server --config config.toml
```

---

## GPU Variables

### NVIDIA CUDA

| Variable | Description | Example |
|----------|-------------|---------|
| `CUDA_VISIBLE_DEVICES` | Visible GPUs | `0,1` |
| `CUDA_HOME` | CUDA installation | `/usr/local/cuda` |
| `CUDA_DEVICE_ORDER` | GPU ordering | `PCI_BUS_ID` |

**Examples:**

```bash
# Use only GPU 0
CUDA_VISIBLE_DEVICES=0 rullur-server --config config.toml

# Use GPUs 0 and 1
CUDA_VISIBLE_DEVICES=0,1 rullur-server --config config.toml

# Disable all GPUs (force CPU)
CUDA_VISIBLE_DEVICES= rullur-server --config config.toml

# Use GPUs in PCI bus order
CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=0,1 rullur-server --config config.toml
```

### AMD ROCm

| Variable | Description | Example |
|----------|-------------|---------|
| `HIP_VISIBLE_DEVICES` | Visible GPUs | `0,1` |
| `ROCM_PATH` | ROCm installation | `/opt/rocm` |
| `HSA_OVERRIDE_GFX_VERSION` | Override GPU version | `10.3.0` |

**Examples:**

```bash
# Use only GPU 0
HIP_VISIBLE_DEVICES=0 rullur-server --config config.toml

# Set ROCm path
ROCM_PATH=/opt/rocm-6.0 rullur-server --config config.toml
```

### Apple Metal

No additional environment variables needed. Metal is enabled automatically on macOS.

---

## Rust Variables

### Logging

| Variable | Description | Example |
|----------|-------------|---------|
| `RUST_LOG` | Rust log filter | `rullur=debug` |
| `RUST_BACKTRACE` | Enable backtraces | `1` or `full` |

**RUST_LOG Syntax:**

```bash
# All modules at debug level
RUST_LOG=debug

# Specific module
RUST_LOG=rullur_api=debug

# Multiple modules
RUST_LOG=rullur_api=debug,rullur_executor=info

# With filters
RUST_LOG="rullur=debug,hyper=warn,tower=warn"
```

**Examples:**

```bash
# Debug logging for Rullur
RUST_LOG=rullur=debug rullur-server --config config.toml

# Full backtraces on errors
RUST_BACKTRACE=full rullur-server --config config.toml

# Debug with clean output
RUST_LOG="rullur=debug,hyper=warn" rullur-server --config config.toml
```

### Compilation

| Variable | Description | Example |
|----------|-------------|---------|
| `RUSTFLAGS` | Compiler flags | `-C target-cpu=native` |
| `CARGO_TARGET_DIR` | Build directory | `./target` |

**Examples:**

```bash
# Optimize for local CPU
RUSTFLAGS="-C target-cpu=native" cargo build --release

# Enable specific features
RUSTFLAGS="-C target-feature=+avx2,+fma" cargo build --release
```

---

## Memory Variables

### System Memory

| Variable | Description | Example |
|----------|-------------|---------|
| `MALLOC_ARENA_MAX` | Limit glibc arenas | `2` |
| `MALLOC_MMAP_THRESHOLD_` | mmap threshold | `131072` |

**For memory-constrained systems:**

```bash
MALLOC_ARENA_MAX=2 rullur-server --config config.toml
```

### GPU Memory

| Variable | Description | Example |
|----------|-------------|---------|
| `PYTORCH_CUDA_ALLOC_CONF` | PyTorch allocator | `max_split_size_mb:512` |

---

## Network Variables

| Variable | Description | Example |
|----------|-------------|---------|
| `HTTP_PROXY` | HTTP proxy | `http://proxy:8080` |
| `HTTPS_PROXY` | HTTPS proxy | `https://proxy:8080` |
| `NO_PROXY` | Bypass proxy | `localhost,127.0.0.1` |

**For downloading models behind proxy:**

```bash
HTTPS_PROXY=http://proxy:8080 huggingface-cli download model-name
```

---

## Container Variables

### Docker

```bash
docker run -d \
  -e RULLUR_PORT=8000 \
  -e RULLUR_LOG_LEVEL=info \
  -e CUDA_VISIBLE_DEVICES=0 \
  rullur:latest
```

### Docker Compose

```yaml
services:
  rullur:
    environment:
      - RULLUR_PORT=8000
      - RULLUR_LOG_LEVEL=info
      - CUDA_VISIBLE_DEVICES=0
```

### Kubernetes

```yaml
env:
  - name: RULLUR_PORT
    value: "8000"
  - name: RULLUR_LOG_LEVEL
    value: "info"
  - name: CUDA_VISIBLE_DEVICES
    value: "0"
```

---

## Priority Order

Environment variables override config file settings:

1. **Highest:** Command-line arguments
2. **Middle:** Environment variables
3. **Lowest:** Config file

**Example:**

```bash
# config.toml has port = 8000
# Environment has RULLUR_PORT=9000
# CLI has --port 9001

# Result: port 9001 (CLI wins)
RULLUR_PORT=9000 rullur-server --config config.toml --port 9001
```

---

## Common Configurations

### Development

```bash
export RULLUR_LOG_LEVEL=debug
export RUST_BACKTRACE=1
export RULLUR_BACKEND=cpu
```

### Production

```bash
export RULLUR_LOG_LEVEL=info
export CUDA_VISIBLE_DEVICES=0,1
export MALLOC_ARENA_MAX=2
```

### CI/CD

```bash
export RULLUR_LOG_LEVEL=warn
export RUST_BACKTRACE=1
export CARGO_TARGET_DIR=/tmp/target
```

---

## Troubleshooting

### Variable Not Taking Effect

1. Check spelling (case-sensitive)
2. Verify export vs inline usage
3. Check priority order

### GPU Not Detected

```bash
# Check CUDA devices
echo $CUDA_VISIBLE_DEVICES
nvidia-smi

# Check ROCm devices
echo $HIP_VISIBLE_DEVICES
rocm-smi
```

### Logging Not Working

```bash
# Verify RUST_LOG format
RUST_LOG=rullur=trace rullur-server --help

# Check for typos
echo $RUST_LOG
```

---

## Next Steps

- [CLI Reference](cli.md) - Command-line options
- [Configuration Reference](config.md) - Config file options
- [Running the Server](../user-guide/running-server.md) - Server guide
