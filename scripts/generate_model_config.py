#!/usr/bin/env python3
"""generate_model_config.py — Generate a Rullur model config TOML for benchmarking.

Usage:
    python scripts/generate_model_config.py \
        --model-path ./models/meta-llama/Llama-3.1-8B-Instruct \
        --architecture llama \
        --backend cuda \
        --port 8000 \
        > /tmp/model_config.toml
"""

import argparse
import json
import os
import sys
from pathlib import Path

# Architecture mappings from model family names to Rullur architecture strings
FAMILY_TO_ARCH = {
    "llama": "llama",
    "llama-3": "llama",
    "mistral": "mistral",
    "mixtral": "mixtral",
    "phi-3": "phi",
    "phi-4": "phi",
    "qwen2": "qwen",
    "gemma-2": "gemma",
    "deepseek-v2": "llama",  # Approximate; DeepSeek uses its own but often maps to llama-like
    "mamba": "mamba",        # May not be supported yet; placeholder
    "llava": "llama",        # LLaVA uses LLaMA backbone
    "whisper": "whisper",    # May not be supported yet; placeholder
    "falcon": "falcon",
    "gpt-j": "gptj",
    "starcoder": "starcoder",
    "dbrx": "dbrx",          # May not be supported yet; placeholder
    "command-r": "cohere",   # May not be supported yet; placeholder
    "granite": "granite",
}


def guess_architecture(model_path: str) -> str | None:
    """Guess architecture from model directory name or config.json."""
    path = Path(model_path)
    name_lower = path.name.lower()

    # Try to read config.json architecture
    config_json = path / "config.json"
    if config_json.exists():
        try:
            with open(config_json) as f:
                cfg = json.load(f)
            arch = cfg.get("architectures", [None])[0]
            if arch:
                mapping = {
                    "LlamaForCausalLM": "llama",
                    "MistralForCausalLM": "mistral",
                    "MixtralForCausalLM": "mixtral",
                    "PhiForCausalLM": "phi",
                    "Phi3ForCausalLM": "phi",
                    "GemmaForCausalLM": "gemma",
                    "Gemma2ForCausalLM": "gemma",
                    "Qwen2ForCausalLM": "qwen",
                    "FalconForCausalLM": "falcon",
                    "GPTJForCausalLM": "gptj",
                    "GPTNeoForCausalLM": "gptneo",
                    "Starcoder2ForCausalLM": "starcoder",
                    "WhisperForConditionalGeneration": "whisper",
                    "MambaForCausalLM": "mamba",
                    "LlavaForConditionalGeneration": "llava",
                    "CohereForCausalLM": "cohere",
                    "DbrxForCausalLM": "dbrx",
                    "GraniteForCausalLM": "granite",
                }
                return mapping.get(arch)
        except Exception:
            pass

    # Fallback to name heuristics
    if "llama" in name_lower or "tinyllama" in name_lower:
        return "llama"
    if "mistral" in name_lower:
        return "mistral"
    if "mixtral" in name_lower:
        return "mixtral"
    if "phi" in name_lower:
        return "phi"
    if "gemma" in name_lower:
        return "gemma"
    if "qwen" in name_lower:
        return "qwen"
    if "falcon" in name_lower:
        return "falcon"
    if "gpt-j" in name_lower or "gptj" in name_lower:
        return "gptj"
    if "starcoder" in name_lower:
        return "starcoder"
    if "granite" in name_lower:
        return "granite"

    return None


def find_weights(path: Path) -> tuple[str, str]:
    """Find the first safetensors or pytorch weights file."""
    # Prefer .safetensors
    for f in sorted(path.glob("*.safetensors")):
        return str(f), "safetensors"
    # Fallback to bin
    for f in sorted(path.glob("*.bin")):
        return str(f), "pytorch"
    return "", "safetensors"


def find_tokenizer(path: Path) -> str:
    """Find tokenizer.json or fallback to tokenizer config."""
    tok = path / "tokenizer.json"
    if tok.exists():
        return str(tok)
    # Some models ship tokenizer in a separate dir; just return path and hope
    return str(path)


def generate_config(
    model_path: str,
    architecture: str | None,
    backend: str,
    port: int,
    max_batch_size: int,
    max_seq_len: int,
) -> str:
    path = Path(model_path)
    arch = architecture or guess_architecture(model_path) or "llama"
    weights_path, weights_format = find_weights(path)
    tokenizer_path = find_tokenizer(path)

    if not weights_path:
        print(f"warning: no weights found in {model_path}", file=sys.stderr)

    # Derive model name from directory
    model_name = path.name

    lines = [
        "# Auto-generated model config for Rullur benchmark grid",
        "",
        "[model]",
        f'name = "{model_name}"',
        f'architecture = "{arch}"',
        'size = "custom"',
        "",
        "[model.params]",
        "# Parameters are auto-detected from config.json when possible",
        "",
        "[weights]",
        f'path = "{weights_path}"',
        f'format = "{weights_format}"',
        "",
        "[tokenizer]",
        f'path = "{tokenizer_path}"',
        "",
        "[runtime]",
        f'backend = "{backend}"',
        f"max_batch_size = {max_batch_size}",
        f"max_seq_len = {max_seq_len}",
        "use_kv_cache = true",
        "",
        "[server]",
        'host = "0.0.0.0"',
        f"port = {port}",
        "enable_cors = true",
        'log_level = "debug"',
        "",
        "[generation]",
        "default_max_tokens = 512",
        "default_temperature = 0.7",
        "default_top_p = 0.9",
        "default_top_k = 50",
        "stop_token_ids = [2]",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Rullur model config TOML")
    parser.add_argument("--model-path", required=True, help="Path to model directory")
    parser.add_argument("--architecture", default=None, help="Override architecture detection")
    parser.add_argument("--backend", default="cuda", help="Runtime backend")
    parser.add_argument("--port", type=int, default=8000, help="Server port")
    parser.add_argument("--max-batch-size", type=int, default=8, help="Max batch size")
    parser.add_argument("--max-seq-len", type=int, default=4096, help="Max sequence length")
    parser.add_argument("--output", default=None, help="Output file (default stdout)")
    args = parser.parse_args()

    config = generate_config(
        model_path=args.model_path,
        architecture=args.architecture,
        backend=args.backend,
        port=args.port,
        max_batch_size=args.max_batch_size,
        max_seq_len=args.max_seq_len,
    )

    if args.output:
        with open(args.output, "w") as f:
            f.write(config)
        print(f"Wrote config to {args.output}", file=sys.stderr)
    else:
        print(config)


if __name__ == "__main__":
    main()
