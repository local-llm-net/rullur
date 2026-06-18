# CLI Reference

Rullur provides a unified command-line interface for downloading, running, serving, converting, inspecting, validating, and benchmarking LLM models. All functionality is accessed through the `rullur` binary and its subcommands.

```
rullur <COMMAND> [OPTIONS]
```

Use `rullur --help` for a summary of all commands, or `rullur <COMMAND> --help` for detailed help on a specific subcommand.

---

## Core Workflow

These are the primary commands for getting a model, running inference locally, and serving an API.

### download

Download models from HuggingFace Hub.

**Synopsis**

```
rullur download [MODEL_ID] [-o OUTPUT] [-l/--list]
```

**Arguments and Flags**

| Name | Short | Type | Default | Description |
|------|-------|------|---------|-------------|
| `MODEL_ID` | | positional | `""` | HuggingFace model ID (e.g., `HuggingFaceTB/SmolLM2-135M`) |
| `--output` | `-o` | path | `~/.cache/rullur/models/<model_name>` | Directory to save downloaded model files |
| `--list` | `-l` | flag | `false` | List recommended small models for testing |

**Examples**

```bash
# List recommended models for testing
rullur download --list

# Download a specific model to the default cache location
rullur download HuggingFaceTB/SmolLM2-135M

# Download a model to a custom directory
rullur download meta-llama/Llama-2-7b-hf -o ./models/llama-2-7b
```

---

### run

Run text generation inference locally from the command line.

**Synopsis**

```
rullur run -m MODEL -p PROMPT [-n MAX_TOKENS] [-t TEMPERATURE] [--top-p TOP_P] [-v]
```

**Arguments and Flags**

| Name | Short | Type | Default | Description |
|------|-------|------|---------|-------------|
| `--model` | `-m` | path | *required* | Path to the model directory |
| `--prompt` | `-p` | string | `"Hello, I am"` | Input prompt for text generation |
| `--max-tokens` | `-n` | integer | `50` | Maximum number of tokens to generate |
| `--temperature` | `-t` | float | `0.7` | Sampling temperature (0 = greedy decoding) |
| `--top-p` | | float | `0.9` | Top-p (nucleus) sampling threshold |
| `--verbose` | `-v` | flag | `false` | Show detailed output (timing, token counts, architecture) |

**Examples**

```bash
# Basic generation with default parameters
rullur run -m ./models/tinyllama -p "Once upon a time"

# Greedy decoding (deterministic output)
rullur run -m ./models/tinyllama -p "The capital of France is" -t 0

# Generate a longer response with verbose output
rullur run -m ./models/llama-2-7b -p "Explain quantum computing" -n 200 -v

# Creative generation with high temperature
rullur run -m ./models/mistral-7b -p "Write a haiku about" -t 1.0 --top-p 0.95
```

---

### serve

Start the HTTP API server with OpenAI and vLLM compatible endpoints.

**Synopsis**

```
rullur serve [--host HOST] [--port PORT] [--backend BACKEND] [-c CONFIG] [--log-level LEVEL] [--model MODEL] [--no-cors]
```

**Arguments and Flags**

| Name | Short | Type | Default | Description |
|------|-------|------|---------|-------------|
| `--host` | | string | `0.0.0.0` | Host address to bind the server to |
| `--port` | | integer | `8000` | Port number to listen on |
| `--backend` | | string | `auto` | Compute backend (`cpu`, `cuda`, `metal`, `auto`) |
| `--config` | `-c` | path | *none* | Path to model configuration TOML file |
| `--log-level` | | string | `info` | Log verbosity (`trace`, `debug`, `info`, `warn`, `error`) |
| `--model` | | string | `rullur` | Model name reported in API responses |
| `--no-cors` | | flag | `false` | Disable CORS headers on responses |

**Examples**

```bash
# Start server with default settings (placeholder mode)
rullur serve

# Start server with a model configuration file
rullur serve -c ./examples/configs/model_config.toml

# Start on a specific port with CUDA backend
rullur serve --port 9000 --backend cuda

# Production setup with custom host, port, and log level
rullur serve --host 127.0.0.1 --port 8080 --log-level warn -c ./prod_config.toml
```

---

## Format Tools

These commands work with Rullur's native `.rullur` weight format for conversion, inspection, validation, and benchmarking.

### convert

Convert model weight files from external formats (SafeTensors, GGUF, PyTorch) to Rullur's native `.rullur` format, with optional quantization.

**Synopsis**

```
rullur convert -i INPUT -o OUTPUT [-q QUANTIZE] [-v]
```

**Arguments and Flags**

| Name | Short | Type | Default | Description |
|------|-------|------|---------|-------------|
| `--input` | `-i` | path | *required* | Input file path (SafeTensors, GGUF, etc.) |
| `--output` | `-o` | path | *required* | Output `.rullur` file path |
| `--quantize` | `-q` | string | *none* | Quantization method: `int8`, `int4`, or `nf4` |
| `--verbose` | `-v` | flag | `false` | Show detailed conversion progress |

**Examples**

```bash
# Convert SafeTensors to Rullur format
rullur convert -i ./models/llama-2-7b/model.safetensors -o ./models/llama-2-7b.rullur

# Convert with INT4 quantization for reduced memory usage
rullur convert -i ./models/llama-2-7b/model.safetensors -o ./models/llama-2-7b-int4.rullur -q int4

# Convert with verbose progress output
rullur convert -i ./models/mistral-7b/model.safetensors -o ./models/mistral-7b.rullur -v
```

---

### info

Display metadata and structure information for a `.rullur` weight file.

**Synopsis**

```
rullur info FILE
```

**Arguments and Flags**

| Name | Short | Type | Default | Description |
|------|-------|------|---------|-------------|
| `FILE` | | positional | *required* | Path to a `.rullur` file |

**Examples**

```bash
# Show model file information
rullur info ./models/llama-2-7b.rullur

# Inspect a quantized model
rullur info ./models/llama-2-7b-int4.rullur
```

---

### validate

Verify the integrity of a `.rullur` weight file by checking checksums and structure.

**Synopsis**

```
rullur validate FILE
```

**Arguments and Flags**

| Name | Short | Type | Default | Description |
|------|-------|------|---------|-------------|
| `FILE` | | positional | *required* | Path to a `.rullur` file |

**Examples**

```bash
# Validate a model file after download or conversion
rullur validate ./models/llama-2-7b.rullur

# Validate before deploying to production
rullur validate ./models/prod/mistral-7b-int8.rullur
```

---

### benchmark

Measure loading and initialization performance for a `.rullur` weight file.

**Synopsis**

```
rullur benchmark FILE [-i ITERATIONS]
```

**Arguments and Flags**

| Name | Short | Type | Default | Description |
|------|-------|------|---------|-------------|
| `FILE` | | positional | *required* | Path to a `.rullur` file |
| `--iterations` | `-i` | integer | `100` | Number of benchmark iterations |

**Examples**

```bash
# Run default benchmark (100 iterations)
rullur benchmark ./models/llama-2-7b.rullur

# Quick benchmark with fewer iterations
rullur benchmark ./models/llama-2-7b.rullur -i 10

# Thorough benchmark for performance comparison
rullur benchmark ./models/llama-2-7b.rullur -i 500
```

---

## Global Options

| Flag | Description |
|------|-------------|
| `--help` | Print help information for any command |
| `--version` | Print Rullur version |

---

## Next Steps

- [Running Inference](running-inference.md) -- Detailed guide to local text generation
- [Serving Models](serving-models.md) -- Deploy models as an HTTP API
- [Model Management](model-management.md) -- Download, convert, and manage models
