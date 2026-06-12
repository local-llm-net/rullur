#!/usr/bin/env python3
"""eval_runner.py — HumanEval, GSM8K, MMLU correctness checker.

Usage:
    python scripts/eval_runner.py \
        --engine rullur --model meta-llama/Llama-3.1-8B-Instruct \
        --base-url http://localhost:8000 \
        --suite correctness \
        --corpus ./benchmark-corpus \
        --output /tmp/results/llama_rullur_correct.json
"""

import argparse
import asyncio
import json
import os
import re
import sys
from dataclasses import dataclass
from typing import Any

import aiohttp


@dataclass
class EvalResult:
    dataset: str
    engine: str
    model: str
    total: int
    correct: int
    accuracy: float
    details: list[dict[str, Any]]


def load_corpus(corpus_dir: str, dataset: str) -> list[dict[str, Any]]:
    """Load benchmark corpus file. Accepts both JSONL (one object per line) and
    a single top-level JSON array — the files in benchmark-corpus/ today ship
    as `.jsonl` extensions but actually contain JSON arrays, which the strict
    per-line loader rejected with "Expecting value: line 2 column 1". Skips
    blank lines for tolerance to either format with trailing newlines.
    """
    path = os.path.join(corpus_dir, f"{dataset}.jsonl")
    if not os.path.exists(path):
        return []
    with open(path) as f:
        raw = f.read()
    stripped = raw.lstrip()
    if stripped.startswith("["):
        try:
            data = json.loads(raw)
        except json.JSONDecodeError:
            return []
        return data if isinstance(data, list) else []
    items: list[dict[str, Any]] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        items.append(json.loads(line))
    return items


async def generate(
    session: aiohttp.ClientSession,
    base_url: str,
    model: str,
    prompt: str,
    max_tokens: int = 256,
) -> str:
    """Call the engine's chat completions endpoint."""
    url = f"{base_url}/v1/chat/completions"
    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt}],
        "max_tokens": max_tokens,
        "temperature": 0.0,
    }
    async with session.post(url, json=payload) as resp:
        if resp.status != 200:
            text = await resp.text()
            raise RuntimeError(f"HTTP {resp.status}: {text[:200]}")
        data = await resp.json()
        choices = data.get("choices", [])
        if choices:
            return choices[0].get("message", {}).get("content", "")
    return ""


def extract_python_code(text: str) -> str:
    """Extract first Python code block or return raw text."""
    match = re.search(r"```python\n(.*?)\n```", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    match = re.search(r"```\n(.*?)\n```", text, re.DOTALL)
    if match:
        return match.group(1).strip()
    return text.strip()


def extract_numeric_answer(text: str) -> str | None:
    """Extract the last number from text as answer for GSM8K."""
    numbers = re.findall(r"-?\d+\.?\d*", text.replace(",", ""))
    if numbers:
        return numbers[-1]
    return None


def extract_mmlu_choice(text: str) -> str | None:
    """Extract A/B/C/D from MMLU output."""
    text = text.strip().upper()
    match = re.search(r"\b([A-D])\b", text)
    if match:
        return match.group(1)
    return None


def run_humaneval_code(code: str, test: str, timeout_sec: int = 5) -> bool:
    """Execute candidate code + test in a sandboxed subprocess."""
    import subprocess
    import tempfile

    full = code + "\n\n" + test
    with tempfile.NamedTemporaryFile(mode="w", suffix=".py", delete=False) as f:
        f.write(full)
        fname = f.name

    try:
        proc = subprocess.run(
            [sys.executable, fname],
            capture_output=True,
            text=True,
            timeout=timeout_sec,
        )
        return proc.returncode == 0
    except subprocess.TimeoutExpired:
        return False
    except Exception:
        return False
    finally:
        try:
            os.unlink(fname)
        except OSError:
            pass


async def eval_humaneval(
    session: aiohttp.ClientSession,
    base_url: str,
    model: str,
    corpus_dir: str,
) -> EvalResult:
    """Evaluate first 40 HumanEval problems."""
    items = load_corpus(corpus_dir, "humaneval-40")
    correct = 0
    details = []

    for item in items:
        prompt = item["prompt"]
        test = item.get("test", "")
        canonical = item.get("canonical_solution", "")

        generated = await generate(session, base_url, model, prompt, max_tokens=512)
        code = extract_python_code(generated)

        # Fallback: if generated doesn't include prompt skeleton, prepend
        if "def " not in code and "def " in prompt:
            code = prompt + code

        passed = run_humaneval_code(code, test) if test else False
        if passed:
            correct += 1

        details.append({
            "task_id": item.get("task_id"),
            "passed": passed,
            "generated": code[:500],
        })

    return EvalResult(
        dataset="humaneval-40",
        engine="",
        model=model,
        total=len(items),
        correct=correct,
        accuracy=correct / len(items) if items else 0.0,
        details=details,
    )


async def eval_gsm8k(
    session: aiohttp.ClientSession,
    base_url: str,
    model: str,
    corpus_dir: str,
) -> EvalResult:
    """Evaluate first 200 GSM8K problems."""
    items = load_corpus(corpus_dir, "gsm8k-200")
    correct = 0
    details = []

    for item in items:
        prompt = item["question"]
        answer_raw = str(item.get("answer", ""))
        # Extract numeric part from answer
        expected = extract_numeric_answer(answer_raw)

        generated = await generate(session, base_url, model, prompt, max_tokens=256)
        actual = extract_numeric_answer(generated)

        passed = (actual is not None and expected is not None and actual == expected)
        if passed:
            correct += 1

        details.append({
            "question_id": item.get("id"),
            "passed": passed,
            "expected": expected,
            "actual": actual,
        })

    return EvalResult(
        dataset="gsm8k-200",
        engine="",
        model=model,
        total=len(items),
        correct=correct,
        accuracy=correct / len(items) if items else 0.0,
        details=details,
    )


async def eval_mmlu(
    session: aiohttp.ClientSession,
    base_url: str,
    model: str,
    corpus_dir: str,
) -> EvalResult:
    """Evaluate STEM subset of MMLU."""
    items = load_corpus(corpus_dir, "mmlu-stem")
    correct = 0
    details = []

    for item in items:
        prompt = item["question"]
        choices = item.get("choices", [])
        answer_idx = item.get("answer", -1)
        expected = choices[answer_idx] if 0 <= answer_idx < len(choices) else None

        # Build multiple-choice prompt
        choice_text = "\n".join(f"{chr(65+i)}. {c}" for i, c in enumerate(choices))
        full_prompt = f"{prompt}\n\n{choice_text}\n\nAnswer with the letter only."

        generated = await generate(session, base_url, model, full_prompt, max_tokens=8)
        actual_letter = extract_mmlu_choice(generated)
        actual = choices[ord(actual_letter) - 65] if actual_letter and len(choices) > (ord(actual_letter) - 65) else None

        passed = (actual == expected)
        if passed:
            correct += 1

        details.append({
            "question_id": item.get("id"),
            "passed": passed,
            "expected": expected,
            "actual": actual,
            "generated": generated,
        })

    return EvalResult(
        dataset="mmlu-stem",
        engine="",
        model=model,
        total=len(items),
        correct=correct,
        accuracy=correct / len(items) if items else 0.0,
        details=details,
    )


async def run_correctness(
    base_url: str,
    engine: str,
    model: str,
    corpus_dir: str,
) -> dict[str, Any]:
    timeout = aiohttp.ClientTimeout(total=120)
    async with aiohttp.ClientSession(timeout=timeout) as session:
        humaneval = await eval_humaneval(session, base_url, model, corpus_dir)
        humaneval.engine = engine

        gsm8k = await eval_gsm8k(session, base_url, model, corpus_dir)
        gsm8k.engine = engine

        mmlu = await eval_mmlu(session, base_url, model, corpus_dir)
        mmlu.engine = engine

    def result_to_dict(r: EvalResult) -> dict[str, Any]:
        return {
            "dataset": r.dataset,
            "engine": r.engine,
            "model": r.model,
            "total": r.total,
            "correct": r.correct,
            "accuracy": r.accuracy,
            "details": r.details,
        }

    return {
        "engine": engine,
        "model": model,
        "suite": "correctness",
        "results": [
            result_to_dict(humaneval),
            result_to_dict(gsm8k),
            result_to_dict(mmlu),
        ],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluation runner")
    parser.add_argument("--engine", required=True, choices=["rullur", "vllm", "sglang", "max"])
    parser.add_argument("--model", required=True)
    parser.add_argument("--base-url", default="http://localhost:8000")
    parser.add_argument("--suite", default="correctness")
    parser.add_argument("--corpus", required=True)
    parser.add_argument("--output", required=True)
    args = parser.parse_args()

    result = asyncio.run(run_correctness(args.base_url, args.engine, args.model, args.corpus))

    # Load version metadata if available
    versions: dict[str, Any] = {}
    versions_file = os.environ.get("VERSION_FILE", "")
    if versions_file and os.path.exists(versions_file):
        try:
            with open(versions_file) as f:
                versions = json.load(f)
        except Exception:
            pass
    result["versions"] = versions

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    with open(args.output, "w") as f:
        json.dump(result, f, indent=2)
    print(f"Wrote correctness results to {args.output}")


if __name__ == "__main__":
    main()
