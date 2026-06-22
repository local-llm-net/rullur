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
    """Find the first safetensors or pytorch weights file.

    Skip macOS AppleDouble files (`._<name>`) — they sort before real
    `.safetensors` files alphabetically, and rullur's SafeTensors parser
    blows up on them with "HeaderTooLarge". We saw this on SmolLM2-1.7B
    where a Mac-built tarball carried `._model.safetensors` next to
    `model.safetensors`.
    """
    # Prefer .safetensors
    for f in sorted(path.glob("*.safetensors")):
        if f.name.startswith("._") or f.name.startswith("."):
            continue
        return str(f), "safetensors"
    # Fallback to bin
    for f in sorted(path.glob("*.bin")):
        if f.name.startswith("._") or f.name.startswith("."):
            continue
        return str(f), "pytorch"
    return "", "safetensors"


def find_tokenizer(path: Path) -> str:
    """Find tokenizer.json or fallback to tokenizer config."""
    tok = path / "tokenizer.json"
    if tok.exists():
        return str(tok)
    # Some models ship tokenizer in a separate dir; just return path and hope
    return str(path)


def extract_model_params(path: Path) -> dict:
    """Pull the [model.params] fields rullur's ModelConfig requires straight from
    HF config.json. Rullur fails to load the server otherwise:

        Failed to parse config: TOML parse error at line 8, column 1
        | [model.params]
        | missing field `num_layers`

    HF config.json key names vary per family; collapse them to rullur's
    `num_layers / hidden_size / intermediate_size / num_heads / num_kv_heads /
    vocab_size / max_seq_len / rope_theta / rms_norm_eps`. Falls back to safe
    llama-ish defaults if config.json is missing so the script keeps working
    on minimal model dirs.
    """
    config_json = path / "config.json"
    defaults = {
        "num_layers": 22,
        "hidden_size": 2048,
        "intermediate_size": 5632,
        "num_heads": 32,
        "num_kv_heads": 32,
        "vocab_size": 32000,
        "max_seq_len": 2048,
        "rope_theta": 10000.0,
        "rms_norm_eps": 1e-5,
    }
    if not config_json.exists():
        return defaults
    try:
        with open(config_json) as f:
            cfg = json.load(f)
    except Exception:
        return defaults
    num_heads = cfg.get("num_attention_heads", defaults["num_heads"])
    return {
        "num_layers": cfg.get("num_hidden_layers", defaults["num_layers"]),
        "hidden_size": cfg.get("hidden_size", defaults["hidden_size"]),
        "intermediate_size": cfg.get(
            "intermediate_size", defaults["intermediate_size"]
        ),
        "num_heads": num_heads,
        "num_kv_heads": cfg.get("num_key_value_heads", num_heads),
        "vocab_size": cfg.get("vocab_size", defaults["vocab_size"]),
        "max_seq_len": cfg.get(
            "max_position_embeddings", defaults["max_seq_len"]
        ),
        "rope_theta": cfg.get("rope_theta", defaults["rope_theta"]),
        "rms_norm_eps": cfg.get("rms_norm_eps", defaults["rms_norm_eps"]),
        # llama-family models like SmolLM2, Phi-3, TinyLlama-large vary on this.
        # If the HF config sets it, rullur's loader needs to know so it reuses
        # the input embedding weight as lm_head rather than expecting a
        # separate lm_head.weight tensor (which the file doesn't ship).
        "tie_word_embeddings": bool(cfg.get("tie_word_embeddings", False)),
    }


def generate_config(
    model_path: str,
    architecture: str | None,
    backend: str,
    port: int,
    max_batch_size: int,
    max_seq_len: int,
    gpu_max_batch: int = 0,
) -> str:
    path = Path(model_path)
    arch = architecture or guess_architecture(model_path) or "llama"
    weights_path, weights_format = find_weights(path)
    tokenizer_path = find_tokenizer(path)

    if not weights_path:
        print(f"warning: no weights found in {model_path}", file=sys.stderr)

    # Derive model name from directory
    model_name = path.name
    params = extract_model_params(path)

    lines = [
        "# Auto-generated model config for Rullur benchmark grid",
        "",
        "[model]",
        f'name = "{model_name}"',
        f'architecture = "{arch}"',
        'size = "custom"',
        "",
        "[model.params]",
        f'num_layers = {params["num_layers"]}',
        f'hidden_size = {params["hidden_size"]}',
        f'intermediate_size = {params["intermediate_size"]}',
        f'num_heads = {params["num_heads"]}',
        f'num_kv_heads = {params["num_kv_heads"]}',
        f'vocab_size = {params["vocab_size"]}',
        f'max_seq_len = {params["max_seq_len"]}',
        f'rope_theta = {params["rope_theta"]}',
        f'rms_norm_eps = {params["rms_norm_eps"]}',
        f'tie_word_embeddings = {str(params["tie_word_embeddings"]).lower()}',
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
        # gpu_max_batch gates the GPU KV-cache slot budget AND the scheduler
        # clamp (kv_batch = min(max_batch_size, gpu_max_batch)). Default 1 =
        # single-active-request (verified). Omit when 0 so serde defaults to 1;
        # emit an explicit override only for batched-decode experiments (D011
        # step 3) — raising it >1 is correct only after the per-batch decode
        # plumbing lands (see docs/findings/PAGED_KV_EXECUTION_DISCONNECT.md).
        *(
            [f"gpu_max_batch = {gpu_max_batch}"]
            if gpu_max_batch and gpu_max_batch > 1
            else []
        ),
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
    # max_batch_size defaults to 1 (the verified single-request path). The GPU
    # KV-cache slot budget is gated separately by gpu_max_batch
    # (kv_batch = min(max_batch_size, gpu_max_batch)); raising either alone keeps
    # batch=1. Batched decode (D011 step 3) requires both raised together via
    # --max-batch-size N --gpu-max-batch N — see
    # docs/findings/PAGED_KV_EXECUTION_DISCONNECT.md.
    parser.add_argument("--max-batch-size", type=int, default=1, help="Max batch size")
    parser.add_argument("--max-seq-len", type=int, default=2048, help="Max sequence length")
    # gpu_max_batch override for batched-decode experiments (D011 step 3). 0 =
    # omit (serde defaults to 1, the verified single-request path). >1 also
    # requires --max-batch-size >= gpu_max_batch or the scheduler clamp
    # (min(max_batch_size, gpu_max_batch)) keeps batch=1.
    parser.add_argument(
        "--gpu-max-batch",
        type=int,
        default=0,
        help="GPU KV-cache slot budget / scheduler batch clamp (0 = default 1)",
    )
    parser.add_argument("--output", default=None, help="Output file (default stdout)")
    args = parser.parse_args()

    config = generate_config(
        model_path=args.model_path,
        architecture=args.architecture,
        backend=args.backend,
        port=args.port,
        max_batch_size=args.max_batch_size,
        max_seq_len=args.max_seq_len,
        gpu_max_batch=args.gpu_max_batch,
    )

    if args.output:
        with open(args.output, "w") as f:
            f.write(config)
        print(f"Wrote config to {args.output}", file=sys.stderr)
    else:
        print(config)


if __name__ == "__main__":
    main()
