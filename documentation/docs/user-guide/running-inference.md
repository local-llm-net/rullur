# Running Inference

This guide covers using `rullur run` for local text generation from the command line. For serving models over HTTP, see [Serving Models](serving-models.md).

---

## Basic Usage

The simplest way to generate text is to point `rullur run` at a model directory and provide a prompt:

```bash
rullur run -m ./models/tinyllama -p "Once upon a time"
```

This loads the model from the specified directory, generates up to 50 tokens (the default), and prints the result to stdout.

If you omit the prompt, it defaults to `"Hello, I am"`:

```bash
rullur run -m ./models/tinyllama
```

---

## Generation Parameters

Three parameters control how tokens are sampled during generation.

### Temperature (`-t` / `--temperature`)

Temperature controls the randomness of token selection. It scales the logits (raw model scores) before sampling.

| Value | Behavior |
|-------|----------|
| `0` | Greedy decoding. Always picks the highest-probability token. Deterministic output. |
| `0.1 - 0.5` | Low randomness. Focused, consistent output. |
| `0.7` | Default. Balanced between coherence and variety. |
| `0.8 - 1.0` | Higher randomness. More creative, less predictable. |
| `> 1.0` | Very high randomness. Output may become incoherent at extreme values. |

### Top-p / Nucleus Sampling (`--top-p`)

Top-p sampling restricts the token pool to the smallest set of tokens whose cumulative probability exceeds the threshold `p`. This dynamically adjusts how many tokens are considered at each step.

| Value | Behavior |
|-------|----------|
| `0.1` | Very restrictive. Only the most likely tokens are considered. |
| `0.9` | Default. Keeps most reasonable tokens in the pool. |
| `1.0` | No filtering. All tokens are eligible (sampling is controlled by temperature alone). |

Temperature and top-p work together. Temperature is applied first to scale the probability distribution, then top-p filters the candidate set.

### Maximum Tokens (`-n` / `--max-tokens`)

Sets the upper bound on the number of tokens to generate. Generation stops when this limit is reached or an end-of-sequence token is produced, whichever comes first.

```bash
# Generate up to 200 tokens
rullur run -m ./models/llama-2-7b -p "Explain gravity" -n 200
```

The default is 50 tokens, which is suitable for quick tests. For longer outputs such as paragraphs or code blocks, increase this value.

---

## Choosing a Model

### Model Storage

When you download a model with `rullur download`, it is stored by default in:

```
~/.cache/rullur/models/<model_name>/
```

You can also place models anywhere on disk and reference them by absolute or relative path.

### Listing Downloaded Models

To see recommended small models for testing:

```bash
rullur download --list
```

### Model Directory Structure

A valid model directory should contain:

```
models/tinyllama/
  config.json           # Model architecture configuration
  tokenizer.json        # Tokenizer definition (required)
  tokenizer_config.json # Tokenizer settings
  model-00001-of-00001.safetensors  # Model weights
```

The `config.json` file tells Rullur which architecture to use (LLaMA, Mistral, Phi, etc.). The `tokenizer.json` file is required for encoding prompts and decoding generated tokens.

---

## Verbose Mode

Add the `-v` flag to see detailed information about the inference run:

```bash
rullur run -m ./models/tinyllama -p "Hello world" -v
```

Verbose output includes:

- **Model architecture** detected from `config.json`
- **Weight loading time** in milliseconds
- **Prompt token count** (number of input tokens after tokenization)
- **Generation token count** (number of new tokens produced)
- **Total inference time** and tokens per second
- **Sampling parameters** in use (temperature, top-p)

This is useful for profiling, debugging model loading issues, or verifying that the correct architecture was selected.

---

## Examples

### Greedy Decoding (Deterministic)

When you need reproducible output, set temperature to 0:

```bash
rullur run -m ./models/llama-2-7b \
    -p "The three primary colors are" \
    -t 0
```

This always selects the highest-probability token and produces the same output on every run (given identical model weights and prompt).

### Creative Writing

For more varied and creative output, raise the temperature:

```bash
rullur run -m ./models/mistral-7b \
    -p "Write a short poem about the ocean:" \
    -t 1.0 \
    --top-p 0.95 \
    -n 150
```

### Short Answer

For quick factual lookups, keep generation short:

```bash
rullur run -m ./models/tinyllama \
    -p "Q: What is the speed of light? A:" \
    -n 20 \
    -t 0
```

### Long-Form Generation

For multi-paragraph responses, increase the token limit:

```bash
rullur run -m ./models/llama-2-7b \
    -p "Write a detailed explanation of how neural networks learn:" \
    -n 500 \
    -t 0.7
```

---

## Output Format

`rullur run` prints the generated text directly to stdout. The output includes both the original prompt and the generated continuation, making it easy to pipe into other tools:

```bash
# Save output to a file
rullur run -m ./models/tinyllama -p "Dear diary," -n 100 > output.txt

# Pipe to another program
rullur run -m ./models/tinyllama -p "List 5 items:" -n 100 | head -5
```

When verbose mode is enabled (`-v`), diagnostic information is printed to stderr so it does not interfere with piped output.

---

## Performance Tips

### Use Release Builds

Always run Rullur in release mode for inference. Debug builds are significantly slower due to missing optimizations:

```bash
cargo build --release
```

### Match Model Size to Hardware

Choose a model that fits comfortably in your available memory. See the memory requirements table in [Model Management](model-management.md) for guidance. As a rule of thumb:

| Available Memory | Recommended Model Size |
|-----------------|----------------------|
| 4 GB | Up to 3B parameters (quantized) |
| 8 GB | Up to 7B parameters (INT4/INT8) |
| 16 GB | Up to 7B parameters (FP16) or 13B (quantized) |
| 32 GB+ | 13B+ parameters |

### Use Quantized Models

Quantized models (INT8, INT4, NF4) use less memory and can be faster on hardware with limited bandwidth. Convert models with:

```bash
rullur convert -i ./models/llama-2-7b/model.safetensors \
    -o ./models/llama-2-7b-int4.rullur \
    -q int4
```

See the [Quantization Guide](../models/quantization.md) for details on the trade-offs between precision and performance.

### Use the Native Format

Converting to `.rullur` format with `rullur convert` enables optimized loading paths. Benchmark the difference with:

```bash
rullur benchmark ./models/llama-2-7b.rullur -i 50
```

### Keep Sequence Length Reasonable

Longer prompts require more memory for the KV cache. If you are running into memory limits, try shorter prompts or reduce `--max-tokens`.

---

## Next Steps

- [CLI Reference](cli.md) -- Full reference for all `rullur` subcommands
- [Serving Models](serving-models.md) -- Deploy models as an HTTP API
- [Model Management](model-management.md) -- Download, convert, and manage models
