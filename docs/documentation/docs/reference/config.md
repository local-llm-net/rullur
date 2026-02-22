# Configuration Reference

Complete reference for Rullur TOML configuration files.

## Configuration File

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
log_level = "info"
```

---

## Section Reference

### [model]

Model identification and architecture.

| Option | Type | Required | Default | Description |
|--------|------|----------|---------|-------------|
| `name` | string | Yes | - | Model name (used in API) |
| `architecture` | string | Yes | - | Model architecture |
| `size` | string | No | - | Model size hint |

**Supported architectures:**

```
llama, mistral, mixtral, phi, gemma, qwen, falcon, mpt,
gptj, gptneox, bloom, starcoder, baichuan, yi, mamba,
mamba2, dbrx, internvl, phi3vision, e5mistral, gteqwen, bge
```

**Example:**

```toml
[model]
name = "llama-2-7b"
architecture = "llama"
size = "7b"
```

---

### [weights]

Model weights location and format.

| Option | Type | Required | Default | Description |
|--------|------|----------|---------|-------------|
| `path` | string | Yes | - | Path to weights directory |
| `format` | string | No | `safetensors` | Weight format |

**Supported formats:**
- `safetensors` - Recommended, fastest
- `pytorch` - PyTorch .bin files
- `rullur` - Optimized native format

**Example:**

```toml
[weights]
path = "./models/llama-2-7b"
format = "safetensors"
```

---

### [tokenizer]

Tokenizer configuration.

| Option | Type | Required | Default | Description |
|--------|------|----------|---------|-------------|
| `path` | string | Yes | - | Path to tokenizer.json |

**Example:**

```toml
[tokenizer]
path = "./models/llama-2-7b/tokenizer.json"
```

---

### [runtime]

Runtime and inference settings.

| Option | Type | Required | Default | Description |
|--------|------|----------|---------|-------------|
| `backend` | string | No | `auto` | Compute backend |
| `max_batch_size` | int | No | `8` | Maximum batch size |
| `max_seq_len` | int | No | `2048` | Maximum sequence length |
| `num_threads` | int | No | auto | CPU threads (CPU backend) |
| `gpu_devices` | array | No | `[0]` | GPU device IDs |
| `gpu_memory_fraction` | float | No | `0.9` | GPU memory fraction |

**Backend options:**
- `auto` - Auto-detect best available
- `cpu` - CPU only
- `cuda` - NVIDIA GPU
- `rocm` - AMD GPU
- `metal` - Apple Silicon
- `vulkan` - Cross-platform GPU

**Example:**

```toml
[runtime]
backend = "cuda"
max_batch_size = 16
max_seq_len = 4096
gpu_devices = [0, 1]
gpu_memory_fraction = 0.9
```

---

### [server]

HTTP server configuration.

| Option | Type | Required | Default | Description |
|--------|------|----------|---------|-------------|
| `host` | string | No | `0.0.0.0` | Bind address |
| `port` | int | No | `8000` | Server port |
| `log_level` | string | No | `info` | Log level |

**Log levels:**
- `error` - Errors only
- `warn` - Warnings and errors
- `info` - General information
- `debug` - Detailed debugging
- `trace` - Very verbose

**Example:**

```toml
[server]
host = "0.0.0.0"
port = 8000
log_level = "info"
```

---

### [quantization]

Model quantization settings (optional).

| Option | Type | Required | Default | Description |
|--------|------|----------|---------|-------------|
| `type` | string | Yes | - | Quantization type |
| `bits` | int | No | `4` | Bit width |
| `group_size` | int | No | `128` | Group size |

**Quantization types:**
- `gptq` - GPTQ quantization
- `awq` - AWQ quantization

**Example:**

```toml
[quantization]
type = "gptq"
bits = 4
group_size = 128
```

---

### [lora]

LoRA adapter configuration (optional).

| Option | Type | Required | Default | Description |
|--------|------|----------|---------|-------------|
| `enabled` | bool | No | `false` | Enable LoRA |
| `adapter_path` | string | Yes* | - | Path to adapter |

*Required if `enabled = true`

**Example:**

```toml
[lora]
enabled = true
adapter_path = "./adapters/my-adapter"
```

---

## Complete Examples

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
gpu_devices = [0]

[server]
host = "0.0.0.0"
port = 8000
```

### Quantized Model

```toml
[model]
name = "llama-2-70b-gptq"
architecture = "llama"

[weights]
path = "./models/llama-2-70b-gptq"
format = "safetensors"

[tokenizer]
path = "./models/llama-2-70b-gptq/tokenizer.json"

[quantization]
type = "gptq"
bits = 4
group_size = 128

[runtime]
backend = "cuda"
max_batch_size = 8
max_seq_len = 2048
gpu_devices = [0]

[server]
host = "0.0.0.0"
port = 8000
```

### Multi-GPU

```toml
[model]
name = "llama-2-70b"
architecture = "llama"

[weights]
path = "./models/llama-2-70b"
format = "safetensors"

[tokenizer]
path = "./models/llama-2-70b/tokenizer.json"

[runtime]
backend = "cuda"
max_batch_size = 32
max_seq_len = 4096
gpu_devices = [0, 1, 2, 3]

[server]
host = "0.0.0.0"
port = 8000
```

### With LoRA

```toml
[model]
name = "llama-2-7b-finetuned"
architecture = "llama"

[weights]
path = "./models/llama-2-7b"
format = "safetensors"

[tokenizer]
path = "./models/llama-2-7b/tokenizer.json"

[lora]
enabled = true
adapter_path = "./adapters/custom-adapter"

[runtime]
backend = "cuda"
max_batch_size = 8
max_seq_len = 2048

[server]
host = "0.0.0.0"
port = 8000
```

---

## Validation

Rullur validates configuration on startup:

```
[INFO] Validating configuration...
[ERROR] Invalid configuration: weights.path does not exist
```

Common validation errors:
- Missing required fields
- Invalid paths
- Unsupported values
- Type mismatches

---

## Next Steps

- [CLI Reference](cli.md) - Command-line options
- [Environment Variables](environment.md) - Env var overrides
- [Getting Started](../getting-started/configuration.md) - Configuration guide
