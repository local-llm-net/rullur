# Model Management

This guide covers loading, configuring, and managing models in Rullur.

## Supported Models

Rullur supports 32 model architectures across multiple categories:

### Language Models

| Architecture | Examples |
|-------------|----------|
| `llama` | Llama 2, Llama 3, CodeLlama |
| `mistral` | Mistral 7B |
| `mixtral` | Mixtral 8x7B, 8x22B |
| `phi` | Phi-2, Phi-3 |
| `gemma` | Gemma, Gemma 2 |
| `qwen` | Qwen, Qwen2 |
| `falcon` | Falcon 7B, 40B, 180B |
| `mpt` | MPT-7B, 30B |
| `gptj` | GPT-J 6B |
| `gptneox` | GPT-NeoX 20B |
| `bloom` | BLOOM, BLOOMz |
| `starcoder` | StarCoder, StarCoder2 |
| `baichuan` | Baichuan, Baichuan2 |
| `yi` | Yi 6B, 34B |

### State Space Models

| Architecture | Examples |
|-------------|----------|
| `mamba` | Mamba |
| `mamba2` | Mamba-2 |

### Vision-Language Models

| Architecture | Examples |
|-------------|----------|
| `phi3vision` | Phi-3 Vision |
| `internvl` | InternVL |

### Embedding Models

| Architecture | Examples |
|-------------|----------|
| `e5mistral` | E5-Mistral |
| `gteqwen` | GTE-Qwen |
| `bge` | BGE |

---

## Downloading Models

### From HuggingFace

```bash
# Install huggingface-cli
pip install huggingface_hub

# Download a model
huggingface-cli download meta-llama/Llama-2-7b-hf \
    --local-dir ./models/llama-2-7b

# Download TinyLlama for testing
huggingface-cli download TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
    --local-dir ./models/tinyllama
```

### Model Requirements

Each model directory should contain:

```
models/llama-2-7b/
├── config.json           # Model configuration
├── tokenizer.json        # Tokenizer (required)
├── tokenizer_config.json # Tokenizer config
└── model-*.safetensors   # Model weights
```

---

## Configuration

### Basic Configuration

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
```

### Architecture Selection

The `architecture` field determines which model implementation to use:

```toml
# Llama-based models
[model]
architecture = "llama"

# Mistral models
[model]
architecture = "mistral"

# Mixtral MoE models
[model]
architecture = "mixtral"
```

---

## Weight Formats

Rullur supports multiple weight formats:

| Format | Extension | Description |
|--------|-----------|-------------|
| `safetensors` | `.safetensors` | Recommended, fast loading |
| `pytorch` | `.bin` | PyTorch format |
| `rullur` | `.rullur` | Optimized native format |

### SafeTensors (Recommended)

```toml
[weights]
path = "./models/llama-2-7b"
format = "safetensors"
```

### PyTorch

```toml
[weights]
path = "./models/llama-2-7b"
format = "pytorch"
```

---

## Model Size Considerations

### Memory Requirements

Approximate VRAM/RAM requirements for different model sizes:

| Model Size | FP16 | INT8 | INT4 |
|------------|------|------|------|
| 7B | 14 GB | 7 GB | 4 GB |
| 13B | 26 GB | 13 GB | 7 GB |
| 34B | 68 GB | 34 GB | 17 GB |
| 70B | 140 GB | 70 GB | 35 GB |

### Batch Size Impact

Memory also depends on batch size and sequence length:

```
Total Memory = Model Weights + KV Cache
KV Cache = batch_size × max_seq_len × num_layers × hidden_dim × 2
```

---

## Quantization

Reduce memory usage with quantization:

### GPTQ Quantization

```toml
[model]
name = "llama-2-7b-gptq"
architecture = "llama"

[weights]
path = "./models/llama-2-7b-gptq"
format = "safetensors"

[quantization]
type = "gptq"
bits = 4
group_size = 128
```

### AWQ Quantization

```toml
[quantization]
type = "awq"
bits = 4
```

See [Quantization Guide](../models/quantization.md) for details.

---

## LoRA Adapters

Load fine-tuned adapters on top of base models:

```toml
[model]
name = "llama-2-7b"
architecture = "llama"

[weights]
path = "./models/llama-2-7b"
format = "safetensors"

[lora]
enabled = true
adapter_path = "./adapters/my-adapter"
```

See [LoRA Guide](../models/lora-adapters.md) for details.

---

## Runtime Configuration

### Batch Size

Control concurrent request handling:

```toml
[runtime]
max_batch_size = 8      # Maximum requests per batch
max_seq_len = 2048      # Maximum sequence length
```

Higher batch sizes improve throughput but use more memory.

### CPU Threads

For CPU backend:

```toml
[runtime]
backend = "cpu"
num_threads = 8         # CPU threads for inference
```

---

## Model Listing

Check available models via API:

```bash
curl http://localhost:8000/v1/models
```

Response:

```json
{
  "data": [
    {
      "id": "llama-2-7b",
      "object": "model",
      "owned_by": "rullur"
    }
  ]
}
```

---

## Best Practices

### 1. Use SafeTensors

SafeTensors loads faster and is more secure than PyTorch format.

### 2. Match Architecture

Ensure the `architecture` field matches your model:

```toml
# Wrong - Mistral model with llama architecture
[model]
name = "mistral-7b"
architecture = "llama"  # Should be "mistral"

# Correct
[model]
name = "mistral-7b"
architecture = "mistral"
```

### 3. Consider Quantization

For limited VRAM, use GPTQ or AWQ quantized models.

### 4. Set Appropriate Sequence Length

Don't set `max_seq_len` higher than needed:

```toml
[runtime]
max_seq_len = 2048      # Good for most use cases
# max_seq_len = 8192    # Only if needed, uses more memory
```

---

## Troubleshooting

### Model not found

```
Error: Model not found
```

- Verify `weights.path` exists
- Check file permissions
- Ensure SafeTensors files are present

### Architecture mismatch

```
Error: Unexpected model architecture
```

- Verify `architecture` matches the model
- Check model's `config.json` for architecture hints

### Out of memory

```
Error: CUDA out of memory
```

- Use quantized model (GPTQ/AWQ)
- Reduce `max_batch_size`
- Reduce `max_seq_len`
- Use smaller model

---

## Next Steps

- [Supported Models](../models/supported-models.md) - Full architecture list
- [Quantization](../models/quantization.md) - Reduce memory usage
- [LoRA Adapters](../models/lora-adapters.md) - Fine-tuning
