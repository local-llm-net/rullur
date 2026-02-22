# CLI Reference

Complete command-line interface reference for Rullur.

## Server Command

### rullur-server

Start the inference server.

```bash
rullur-server [OPTIONS]
```

### Options

| Option | Short | Type | Default | Description |
|--------|-------|------|---------|-------------|
| `--config` | `-c` | PATH | - | Path to configuration file |
| `--host` | `-h` | STRING | `0.0.0.0` | Server bind address |
| `--port` | `-p` | INT | `8000` | Server port |
| `--model` | `-m` | STRING | - | Model name |
| `--tokenizer` | `-t` | PATH | - | Path to tokenizer.json |
| `--backend` | `-b` | STRING | `auto` | Backend (auto/cpu/cuda/rocm/metal) |
| `--log-level` | `-l` | STRING | `info` | Log level (error/warn/info/debug/trace) |
| `--help` | | | | Print help message |
| `--version` | `-V` | | | Print version |

### Examples

**Basic usage:**
```bash
rullur-server --config config.toml
```

**Override config settings:**
```bash
rullur-server --config config.toml --port 9000 --log-level debug
```

**Without config file:**
```bash
rullur-server \
    --model llama-2-7b \
    --tokenizer ./models/llama-2-7b/tokenizer.json \
    --host 0.0.0.0 \
    --port 8000 \
    --backend cuda
```

**Development mode:**
```bash
cargo run --release --bin rullur-server -- --config config.toml
```

**With GPU features:**
```bash
cargo run --release --features cuda --bin rullur-server -- --config config.toml --backend cuda
```

---

## Build Commands

### Basic Build

```bash
# Debug build
cargo build

# Release build (optimized)
cargo build --release
```

### Feature Flags

| Feature | Description |
|---------|-------------|
| `cuda` | NVIDIA CUDA support |
| `rocm` | AMD ROCm support |
| `metal` | Apple Metal support |
| `vulkan` | Vulkan support |

```bash
# Single feature
cargo build --release --features cuda

# Multiple features
cargo build --release --features "cuda,vulkan"

# All features
cargo build --release --all-features
```

### Specific Package

```bash
# Build server only
cargo build --release --package rullur-api

# Build specific binary
cargo build --release --bin rullur-server
```

---

## Environment Variables

### Runtime Variables

| Variable | Description | Example |
|----------|-------------|---------|
| `RULLUR_CONFIG` | Config file path | `/etc/rullur/config.toml` |
| `RULLUR_HOST` | Server host | `0.0.0.0` |
| `RULLUR_PORT` | Server port | `8000` |
| `RULLUR_BACKEND` | Backend selection | `cuda` |
| `RULLUR_LOG_LEVEL` | Log level | `debug` |

### GPU Variables

| Variable | Description | Example |
|----------|-------------|---------|
| `CUDA_VISIBLE_DEVICES` | NVIDIA GPU selection | `0,1` |
| `HIP_VISIBLE_DEVICES` | AMD GPU selection | `0` |
| `CUDA_HOME` | CUDA installation path | `/usr/local/cuda` |
| `ROCM_PATH` | ROCm installation path | `/opt/rocm` |

### Rust Variables

| Variable | Description | Example |
|----------|-------------|---------|
| `RUST_LOG` | Rust logging config | `rullur=debug` |
| `RUSTFLAGS` | Compiler flags | `-C target-cpu=native` |

### Usage

```bash
# Set environment variables
export RULLUR_PORT=9000
export RULLUR_LOG_LEVEL=debug
rullur-server --config config.toml

# Inline
RULLUR_PORT=9000 rullur-server --config config.toml

# GPU selection
CUDA_VISIBLE_DEVICES=0 rullur-server --config config.toml
```

---

## Exit Codes

| Code | Meaning |
|------|---------|
| 0 | Success |
| 1 | General error |
| 2 | Configuration error |
| 3 | Model loading error |
| 4 | Server startup error |

---

## Signals

| Signal | Action |
|--------|--------|
| SIGTERM | Graceful shutdown |
| SIGINT (Ctrl+C) | Graceful shutdown |
| SIGHUP | Reload configuration |

---

## Logging

### Log Levels

| Level | Description |
|-------|-------------|
| `error` | Critical errors only |
| `warn` | Warnings and errors |
| `info` | General information |
| `debug` | Detailed debugging |
| `trace` | Very verbose |

### Log Format

```
TIMESTAMP LEVEL TARGET: MESSAGE
```

Example:
```
2024-01-15T10:30:00.123Z INFO  rullur_api::server: Server listening on 0.0.0.0:8000
```

### Filtering

Using `RUST_LOG`:

```bash
# All rullur logs at debug level
RUST_LOG=rullur=debug rullur-server --config config.toml

# Specific module
RUST_LOG=rullur_api=debug rullur-server --config config.toml

# Multiple modules
RUST_LOG=rullur_api=debug,rullur_executor=info rullur-server --config config.toml
```

---

## Help Output

```
$ rullur-server --help

Rullur inference server

Usage: rullur-server [OPTIONS]

Options:
  -c, --config <FILE>     Path to configuration file
  -h, --host <HOST>       Server bind address [default: 0.0.0.0]
  -p, --port <PORT>       Server port [default: 8000]
  -m, --model <NAME>      Model name
  -t, --tokenizer <PATH>  Path to tokenizer.json
  -b, --backend <TYPE>    Backend selection [possible values: auto, cpu, cuda, rocm, metal, vulkan]
  -l, --log-level <LEVEL> Log level [possible values: error, warn, info, debug, trace]
      --help              Print help
  -V, --version           Print version
```

---

## Next Steps

- [Configuration Reference](config.md) - Config file options
- [Environment Variables](environment.md) - All env vars
- [Running the Server](../user-guide/running-server.md) - Usage guide
