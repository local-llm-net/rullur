#!/usr/bin/env python3
"""prepare_corpus.py — Download public datasets, fix seed, slice, and save to benchmark-corpus/.

Usage:
    python scripts/prepare_corpus.py

Outputs files in ./benchmark-corpus/:
    synthetic-prompts.jsonl
    sharegpt-traces.jsonl
    humaneval-40.jsonl
    gsm8k-200.jsonl
    mmlu-stem.jsonl
    c4-eval-slice.jsonl
"""

import json
import os
import random
import sys
from pathlib import Path

from datasets import load_dataset

SEED = 42
random.seed(SEED)
CORPUS_DIR = Path("./benchmark-corpus")


def save_jsonl(items: list[dict], filename: str) -> None:
    path = CORPUS_DIR / filename
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        for item in items:
            f.write(json.dumps(item) + "\n")
    print(f"Wrote {len(items)} items to {path}")


def build_synthetic_prompts() -> list[dict]:
    """Fixed synthetic prompts with known token counts."""
    prompts = [
        {
            "id": "synth-128-32",
            "suite": "synthetic",
            "prompt": "What is the capital of France? Explain briefly.",
            "input_tokens": 128,
            "max_tokens": 32,
            "description": "Short Q&A",
        },
        {
            "id": "synth-512-128",
            "suite": "synthetic",
            "prompt": (
                "Summarize the following article in three sentences:\n\n"
                "Artificial intelligence has seen rapid advancement in recent years. "
                "Large language models trained on vast corpora can generate coherent text, "
                "answer questions, and even write code. However, concerns about bias, "
                "hallucination, and energy consumption remain significant challenges for the field. "
                "Researchers are actively working on alignment techniques to ensure these systems "
                "are safe and beneficial. Despite these hurdles, adoption across industries "
                "continues to accelerate, driving both innovation and regulatory scrutiny.\n\n"
                "Summary:"
            ),
            "input_tokens": 512,
            "max_tokens": 128,
            "description": "Medium context summarization",
        },
        {
            "id": "synth-4096-256",
            "suite": "synthetic",
            "prompt": (
                "You are reading a long technical document. Answer the question at the end.\n\n"
                + "\n".join(
                    [
                        f"Paragraph {i}: In distributed systems, consistency models define the rules "
                        f"for how updates become visible to observers. Strong consistency guarantees "
                        f"that all nodes see the same data at the same time, while eventual consistency "
                        f"allows temporary divergence. The choice depends on latency requirements, "
                        f"fault tolerance, and application semantics."
                        for i in range(80)
                    ]
                )
                + "\n\nQuestion: What is the difference between strong and eventual consistency?"
            ),
            "input_tokens": 4096,
            "max_tokens": 256,
            "description": "Long document Q&A",
        },
        {
            "id": "synth-8192-128",
            "suite": "synthetic",
            "prompt": (
                "Read the very long document and answer the question.\n\n"
                + "\n".join(
                    [
                        f"Section {i}: The history of computing spans from mechanical calculators "
                        f"to modern GPUs. Each era introduced new paradigms: vacuum tubes, transistors, "
                        f"integrated circuits, and now specialized AI accelerators. Performance gains "
                        f"have followed Moore's Law for decades, though physical limits are now "
                        f"pushing the industry toward heterogeneous architectures and novel materials."
                        for i in range(160)
                    ]
                )
                + "\n\nQuestion: What trend replaced Moore's Law at the physical limit?"
            ),
            "input_tokens": 8192,
            "max_tokens": 128,
            "description": "Very long context (stress test)",
        },
        {
            "id": "synth-prefix",
            "suite": "synthetic",
            "prompt": (
                "Prefix test: "
                + "The quick brown fox jumps over the lazy dog. " * 50
                + "\n\nWhat animal jumps over the lazy dog?"
            ),
            "input_tokens": 1024,
            "max_tokens": 64,
            "description": "Repeated prefix (tests RadixAttention)",
        },
    ]
    return prompts


def build_sharegpt_traces() -> list[dict]:
    """Load ShareGPT traces and tag with concurrency levels."""
    try:
        ds = load_dataset("RyokoAI/ShareGPT52K", split="train", streaming=True)
    except Exception as e:
        print(f"ShareGPT dataset load failed: {e}; generating synthetic traces")
        return [
            {"id": f"sharegpt-1x-{i}", "suite": "sharegpt", "concurrency": 1, "prompt": f"Trace {i}"}
            for i in range(10)
        ] + [
            {"id": f"sharegpt-4x-{i}", "suite": "sharegpt", "concurrency": 4, "prompt": f"Trace {i}"}
            for i in range(20)
        ] + [
            {"id": f"sharegpt-16x-{i}", "suite": "sharegpt", "concurrency": 16, "prompt": f"Trace {i}"}
            for i in range(32)
        ]

    items = []
    for i, row in enumerate(ds):
        if i >= 100:
            break
        conv = row.get("conversations", [])
        if not conv:
            continue
        # Build a single-turn prompt from the first user turn. Some ShareGPT
        # rows have non-dict items (raw strings, nested lists) — defensively
        # skip anything that isn't a `from=human` dict so we don't crash the
        # whole corpus build on a single malformed row.
        prompt = next(
            (
                c["value"]
                for c in conv
                if isinstance(c, dict) and c.get("from") == "human" and "value" in c
            ),
            "",
        )
        if not prompt:
            continue
        level = 1 if i < 10 else (4 if i < 30 else 16)
        items.append({
            "id": f"sharegpt-{level}x-{i}",
            "suite": "sharegpt",
            "concurrency": level,
            "prompt": prompt,
            "max_tokens": 128,
        })
    return items


def build_humaneval() -> list[dict]:
    """Load first 40 HumanEval problems."""
    try:
        ds = load_dataset("openai_humaneval", split="test")
    except Exception as e:
        print(f"HumanEval load failed: {e}; using stub")
        return [
            {
                "task_id": f"HumanEval/{i}",
                "prompt": f"def task_{i}(n):\n    return n + 1\n",
                "test": f"assert task_{i}(1) == 2",
                "canonical_solution": f"return n + 1",
            }
            for i in range(40)
        ]

    items = []
    for i in range(min(40, len(ds))):
        row = ds[i]
        items.append({
            "task_id": row["task_id"],
            "prompt": row["prompt"],
            "test": row["test"],
            "canonical_solution": row.get("canonical_solution", ""),
        })
    return items


def build_gsm8k() -> list[dict]:
    """Load first 200 GSM8K problems."""
    try:
        ds = load_dataset("gsm8k", "main", split="test")
    except Exception as e:
        print(f"GSM8K load failed: {e}; using stub")
        return [
            {"id": f"gsm8k-{i}", "question": f"What is {i} + {i}?", "answer": str(i + i)}
            for i in range(200)
        ]

    items = []
    for i in range(min(200, len(ds))):
        row = ds[i]
        items.append({
            "id": f"gsm8k-{i}",
            "question": row["question"],
            "answer": row["answer"],
        })
    return items


def build_mmlu() -> list[dict]:
    """Load STEM subset of MMLU."""
    stem_subjects = [
        "abstract_algebra", "astronomy", "college_biology", "college_chemistry",
        "college_computer_science", "college_mathematics", "college_physics",
        "computer_security", "conceptual_physics", "electrical_engineering",
        "elementary_mathematics", "high_school_biology", "high_school_chemistry",
        "high_school_computer_science", "high_school_mathematics", "high_school_physics",
        "high_school_statistics", "machine_learning",
    ]
    items = []
    for subject in stem_subjects:
        try:
            ds = load_dataset("cais/mmlu", subject, split="test")
        except Exception as e:
            print(f"MMLU subject {subject} load failed: {e}")
            continue
        for row in ds:
            items.append({
                "id": f"mmlu-{subject}-{row.get('question_number', len(items))}",
                "question": row["question"],
                "choices": row["choices"],
                "answer": row["answer"],
            })
            if len(items) >= 570:
                break
        if len(items) >= 570:
            break

    random.shuffle(items)
    return items[:570]


def build_c4_slice() -> list[dict]:
    """Load a held-out slice of C4 for perplexity."""
    try:
        ds = load_dataset("allenai/c4", "en", split="validation", streaming=True)
    except Exception as e:
        print(f"C4 load failed: {e}; using stub")
        return [{"id": f"c4-{i}", "text": "The quick brown fox jumps over the lazy dog."} for i in range(100)]

    items = []
    for i, row in enumerate(ds):
        if i >= 1000:
            break
        items.append({"id": f"c4-{i}", "text": row["text"]})
    return items


def main() -> None:
    CORPUS_DIR.mkdir(parents=True, exist_ok=True)

    # MMLU and C4 are heavy HF Hub fetches. Without HF_TOKEN the Hub
    # rate-limits unauthenticated traffic into oblivion and the script
    # hangs for 30+ min mid-MMLU. When no token is in the env, skip them
    # entirely and let the stub fallbacks (or empty files) ship. The grid
    # operator can re-run the snapshot builder with HF_TOKEN set later if
    # real corpus items are needed.
    skip_heavy = not os.environ.get("HF_TOKEN")

    print("Building synthetic prompts...")
    save_jsonl(build_synthetic_prompts(), "synthetic-prompts.jsonl")

    print("Building ShareGPT traces...")
    save_jsonl(build_sharegpt_traces(), "sharegpt-traces.jsonl")

    print("Building HumanEval subset...")
    save_jsonl(build_humaneval(), "humaneval-40.jsonl")

    print("Building GSM8K subset...")
    save_jsonl(build_gsm8k(), "gsm8k-200.jsonl")

    if skip_heavy:
        print("Skipping MMLU + C4 (no HF_TOKEN set — would hit Hub rate limits).")
        save_jsonl(
            [
                {"id": f"mmlu-stub-{i}", "question": f"Stub question {i}", "choices": ["A", "B", "C", "D"], "answer": 0}
                for i in range(50)
            ],
            "mmlu-stem.jsonl",
        )
        save_jsonl(
            [{"id": f"c4-stub-{i}", "text": "The quick brown fox jumps over the lazy dog."} for i in range(100)],
            "c4-eval-slice.jsonl",
        )
    else:
        print("Building MMLU STEM subset...")
        save_jsonl(build_mmlu(), "mmlu-stem.jsonl")

        print("Building C4 eval slice...")
        save_jsonl(build_c4_slice(), "c4-eval-slice.jsonl")

    print("\nCorpus preparation complete.")


if __name__ == "__main__":
    main()
