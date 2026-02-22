# Configuration

Rullur uses TOML configuration files for model and server settings.

## Configuration File

Create a `config.toml` file:

```toml
[model]
name = "llama-2-7b"
architecture = "llama"
size = "7b"

[weights]
path = "/path/to/model"
format = "safetensors"

[tokenizer]
path = "/path/to/tokenizer.json"

[runtime]
backend = "auto"
max_batch_size = 8
max_seq_len = 2048

[server]
host = "0.0.0.0"
port = 8000
```

---

## Configuration Sections

### [model]

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `name` | string | required | Model name (used in API) |
| `architecture` | string | required | Model architecture (see below) |
| `size` | string | - | Model size hint (e.g., "7b", "13b") |

**Supported architectures:**
`llama`, `mistral`, `mixtral`, `phi`, `gemma`, `qwen`, `falcon`, `mpt`, `gptj`, `gptneox`, `bloom`, `starcoder`, `baichuan`, `yi`, `mamba`, `mamba2`, `dbrx`, `internvl`, `phi3vision`, `e5mistral`, `gteqwen`, `bge`

### [weights]

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `path` | string | required | Path to model weights |
| `format` | string | `safetensors` | Weight format: `safetensors`, `rullur`, `pytorch` |

### [tokenizer]

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `path` | string | required | Path to tokenizer.json |

### [runtime]

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `backend` | string | `auto` | Backend: `auto`, `cpu`, `cuda`, `rocm`, `metal`, `vulkan` |
| `max_batch_size` | int | `8` | Maximum batch size |
| `max_seq_len` | int | `2048` | Maximum sequence length |
| `num_threads` | int | auto | Number of CPU threads |

### [server]

| Option | Type | Default | Description |
|--------|------|---------|-------------|
| `host` | string | `0.0.0.0` | Server bind address |
| `port` | int | `8000` | Server port |
| `log_level` | string | `info` | Log level: `debug`, `info`, `warn`, `error` |

---

## Example Configurations

### CPU Inference

```toml
[model]
name = "tinyllama"
architecture = "llama"

[weights]
path = "./models/tinyllama"
format = "safetensors"

[tokenizer]
path = "./models/tinyllama/tokenizer.json"

[runtime]
backend = "cpu"
max_batch_size = 4
max_seq_len = 1024
num_threads = 8

[server]
host = "127.0.0.1"
port = 8000
log_level = "info"
```

### CUDA Inference

```toml
[model]
name = "llama-2-13b"
architecture = "llama"

[weights]
path = "./models/llama-2-13b"
format = "safetensors"

[tokenizer]
path = "./models/llama-2-13b/tokenizer.json"

[runtime]
backend = "cuda"
max_batch_size = 16
max_seq_len = 4096

[server]
host = "0.0.0.0"
port = 8000
```

### Quantized Model

```toml
[model]
name = "llama-2-7b-gptq"
architecture = "llama"

[weights]
path = "./models/llama-2-7b-gptq"
format = "safetensors"

[tokenizer]
path = "./models/llama-2-7b-gptq/tokenizer.json"

[quantization]
type = "gptq"
bits = 4
group_size = 128

[runtime]
backend = "cuda"
max_batch_size = 32
max_seq_len = 2048
```

---

## Environment Variables

Configuration can also be set via environment variables:

| Variable | Description |
|----------|-------------|
| `RULLUR_CONFIG` | Path to config file |
| `RULLUR_LOG_LEVEL` | Log level |
| `RULLUR_HOST` | Server host |
| `RULLUR_PORT` | Server port |
| `RULLUR_BACKEND` | Backend selection |

Example:

```bash
RULLUR_PORT=9000 RULLUR_LOG_LEVEL=debug \
  cargo run --release --bin rullur-server -- --config config.toml
```

---

## CLI Options

The server accepts command-line arguments that override config file settings:

```bash
rullur-server [OPTIONS]

Options:
  -c, --config <FILE>     Config file path
  -h, --host <HOST>       Server host [default: 0.0.0.0]
  -p, --port <PORT>       Server port [default: 8000]
  -b, --backend <BACKEND> Backend selection
  -l, --log-level <LEVEL> Log level
      --help              Print help
```

---

## Next Steps

- [First Request](first-request.md) - Make your first API call
- [Model Management](../user-guide/model-management.md) - Load and manage models
- [API Reference](../user-guide/api-reference.md) - Full API documentation
