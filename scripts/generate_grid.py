#!/usr/bin/env python3
"""generate_grid.py — Render Markdown + JSON grid from benchmark results.

Usage:
    python scripts/generate_grid.py \
        --results-dir ./results \
        --output-md results/MODEL_GRID.md \
        --output-json results/grid_data.json
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

# Model family grid definition (from plan)
MODEL_GRID = [
    {"family": "LLaMA", "model": "TinyLlama/TinyLlama-1.1B-Chat-v1.0", "size": "1.1B", "tier": "4090"},
    {"family": "LLaMA-3", "model": "meta-llama/Llama-3.1-8B-Instruct", "size": "8B", "tier": "A100"},
    {"family": "Mistral", "model": "mistralai/Mistral-7B-Instruct-v0.3", "size": "7B", "tier": "A100"},
    {"family": "Mixtral", "model": "mistralai/Mixtral-8x7B-Instruct-v0.1", "size": "47B", "tier": "H100"},
    {"family": "Phi-3", "model": "microsoft/Phi-3-mini-4k-instruct", "size": "3.8B", "tier": "4090"},
    {"family": "Phi-4", "model": "microsoft/Phi-4-mini-instruct", "size": "3.8B", "tier": "4090"},
    {"family": "Qwen2", "model": "Qwen/Qwen2.5-7B-Instruct", "size": "7B", "tier": "A100"},
    {"family": "Gemma-2", "model": "google/gemma-2-2b-it", "size": "2B", "tier": "4090"},
    {"family": "DeepSeek-V2", "model": "deepseek-ai/DeepSeek-V2-Lite", "size": "16B", "tier": "A100"},
    {"family": "Mamba", "model": "state-spaces/mamba-2.8b", "size": "2.8B", "tier": "4090"},
    {"family": "LLaVA", "model": "liuhaotian/llava-v1.5-7b", "size": "7B", "tier": "A100"},
    {"family": "Whisper", "model": "openai/whisper-base", "size": "74M", "tier": "4090"},
    {"family": "Falcon", "model": "tiiuae/falcon-7b-instruct", "size": "7B", "tier": "A100"},
    {"family": "GPT-J", "model": "EleutherAI/gpt-j-6b", "size": "6B", "tier": "A100"},
    {"family": "StarCoder", "model": "bigcode/starcoder2-3b", "size": "3B", "tier": "4090"},
    {"family": "DBRX", "model": "databricks/dbrx-instruct", "size": "132B", "tier": "H100"},
    {"family": "Command-R", "model": "CohereForAI/c4ai-command-r-08-2024", "size": "35B", "tier": "H100"},
    {"family": "Granite", "model": "ibm-granite/granite-3.1-2b-instruct", "size": "2B", "tier": "4090"},
]

ENGINES = ["vllm", "sglang", "max", "rullur"]


def safe_model_name(model: str) -> str:
    return model.replace("/", "--")


def load_result(results_dir: str, model: str, engine: str) -> dict[str, Any] | None:
    """Load bench_runner.py output for a model × engine."""
    fname = f"{safe_model_name(model)}_{engine}.json"
    path = Path(results_dir) / fname
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def extract_metric(result: dict[str, Any] | None, metric_path: list[str], default: Any = None) -> Any:
    """Drill into nested JSON for a metric."""
    if result is None:
        return default
    current = result
    for key in metric_path:
        if isinstance(current, dict) and key in current:
            current = current[key]
        else:
            return default
    return current


def format_cell(result: dict[str, Any] | None) -> str:
    """Build a concise cell string for the markdown grid."""
    if result is None:
        return "—"

    suites = result.get("suites", [])
    # Prefer synthetic suite for TTFT/TPOT display
    synthetic = next((s for s in suites if s.get("suite", "").startswith("synthetic")), None)
    if synthetic is None:
        synthetic = next((s for s in suites if "sharegpt" in s.get("suite", "")), None)

    ttft = extract_metric(synthetic, ["ttft_ms", "p50"])
    tpot = extract_metric(synthetic, ["tpot_ms", "p50"])
    throughput = extract_metric(synthetic, ["total_throughput_tok_s"])
    errors = extract_metric(synthetic, ["requests_error"], 0)

    parts = []
    if ttft is not None:
        parts.append(f"TTFT {ttft:.0f}ms")
    if tpot is not None:
        parts.append(f"TPOT {tpot:.1f}ms")
    if throughput is not None:
        parts.append(f"{throughput:.1f} tok/s")
    if errors > 0:
        parts.append(f"⚠ {errors} errs")

    if not parts:
        return "—"
    return " | ".join(parts)


def generate_markdown(rows: list[dict[str, Any]]) -> str:
    lines = [
        "# Rullur Benchmark Grid",
        "",
        "| # | Model Family | Test Model | Size | GPU Tier | vLLM | SGLang | MAX | Rullur |",
        "|---|-------------|------------|------|----------|------|--------|-----|--------|",
    ]

    for i, row in enumerate(rows, start=1):
        cells = [
            str(i),
            row["family"],
            f"`{row['model']}`",
            row["size"],
            row["tier"],
            row.get("vllm", "—"),
            row.get("sglang", "—"),
            row.get("max", "—"),
            row.get("rullur", "—"),
        ]
        lines.append("| " + " | ".join(cells) + " |")

    lines.extend([
        "",
        "Legend: `—` = not yet run. `⚠ N errs` = completed with errors.",
        "",
        "## Metrics Reference",
        "",
        "- **TTFT**: Time To First Token (p50)",
        "- **TPOT**: Time Per Output Token (p50)",
        "- **tok/s**: Total throughput (output tokens / wall time)",
    ])

    return "\n".join(lines)


def generate_json(rows: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "version": 1,
        "generated_at": time.time(),
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate benchmark grid")
    parser.add_argument("--results-dir", required=True, help="Directory with bench_runner JSON outputs")
    parser.add_argument("--output-md", required=True, help="Markdown output path")
    parser.add_argument("--output-json", required=True, help="JSON output path")
    args = parser.parse_args()

    rows = []
    for entry in MODEL_GRID:
        model = entry["model"]
        row = {
            "family": entry["family"],
            "model": model,
            "size": entry["size"],
            "tier": entry["tier"],
        }

        for engine in ENGINES:
            result = load_result(args.results_dir, model, engine)
            row[engine] = format_cell(result)
            # Also include raw metrics in JSON output
            if result:
                row[f"{engine}_raw"] = result

        rows.append(row)

    md = generate_markdown(rows)
    os.makedirs(os.path.dirname(args.output_md) or ".", exist_ok=True)
    with open(args.output_md, "w") as f:
        f.write(md)

    j = generate_json(rows)
    os.makedirs(os.path.dirname(args.output_json) or ".", exist_ok=True)
    with open(args.output_json, "w") as f:
        json.dump(j, f, indent=2)

    print(f"Wrote markdown grid to {args.output_md}")
    print(f"Wrote JSON grid to {args.output_json}")


if __name__ == "__main__":
    main()
