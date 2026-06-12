#!/usr/bin/env python3
"""bench_runner.py — Synthetic + ShareGPT benchmark client.

Supports: rullur, vllm, sglang, max

Usage:
    python scripts/bench_runner.py \
        --engine rullur --model meta-llama/Llama-3.1-8B-Instruct \
        --base-url http://localhost:8000 \
        --suite synthetic,sharegpt \
        --corpus ./benchmark-corpus \
        --output /tmp/results/llama_rullur.json \
        --trace /tmp/traces/llama_rullur_requests.jsonl
"""

import argparse
import asyncio
import json
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Any

import aiohttp


def _read_corpus_file(path: str) -> list[dict[str, Any]]:
    """Accept either a JSON array or JSONL (one object per line).
    Files in benchmark-corpus/ today are named `.jsonl` but actually
    contain JSON arrays — the strict per-line loader died on line 2
    (the first array element) with "Expecting value". Skip blank lines
    either way."""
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
    out: list[dict[str, Any]] = []
    for line in raw.splitlines():
        line = line.strip()
        if not line:
            continue
        out.append(json.loads(line))
    return out


def load_corpus(corpus_dir: str, suite: str) -> list[dict[str, Any]]:
    """Load prompts from the benchmark corpus."""
    if suite == "synthetic":
        return _read_corpus_file(os.path.join(corpus_dir, "synthetic-prompts.jsonl"))
    if suite == "sharegpt":
        return _read_corpus_file(os.path.join(corpus_dir, "sharegpt-traces.jsonl"))
    return []


@dataclass
class RequestMetrics:
    prompt_id: str
    engine: str
    model: str
    suite: str
    input_tokens: int = 0
    output_tokens: int = 0
    ttft_ms: float = 0.0
    tpot_ms: float = 0.0
    total_time_ms: float = 0.0
    throughput_tok_s: float = 0.0
    gpu_util: float | None = None
    power_w: float | None = None
    error: str | None = None
    start_ts: float = 0.0
    first_token_ts: float | None = None
    last_token_ts: float | None = None
    token_timestamps: list[float] = field(default_factory=list)


async def run_single_request(
    session: aiohttp.ClientSession,
    base_url: str,
    engine: str,
    model: str,
    prompt: dict[str, Any],
    concurrency_id: int,
) -> RequestMetrics:
    """Execute one request and collect per-token timing."""
    prompt_id = prompt.get("id", f"req-{concurrency_id}")
    m = RequestMetrics(prompt_id=prompt_id, engine=engine, model=model, suite=prompt.get("suite", "unknown"))

    payload = {
        "model": model,
        "messages": [{"role": "user", "content": prompt["prompt"]}],
        "max_tokens": prompt.get("max_tokens", 128),
        "temperature": 0.0,
        "stream": True,
    }

    # Adjust payload shape per engine if needed
    if engine == "vllm":
        payload["messages"] = [{"role": "user", "content": prompt["prompt"]}]
    elif engine == "sglang":
        pass  # OpenAI-compatible
    elif engine == "max":
        pass  # OpenAI-compatible

    url = f"{base_url}/v1/chat/completions"
    m.start_ts = time.time()
    first_token_time: float | None = None
    token_count = 0
    last_token_time = m.start_ts

    try:
        async with session.post(url, json=payload) as resp:
            if resp.status != 200:
                text = await resp.text()
                m.error = f"HTTP {resp.status}: {text[:200]}"
                return m

            # Sniff Content-Type to decide SSE vs single-JSON. rullur's
            # /v1/chat/completions ignores the stream flag and returns one
            # JSON body — bench previously left token_count at 0 because no
            # line started with "data: ". vllm/sglang/max all honor stream.
            content_type = resp.headers.get("Content-Type", "").lower()
            is_sse = "text/event-stream" in content_type

            if is_sse:
                async for line in resp.content:
                    line = line.decode("utf-8").strip()
                    if not line.startswith("data: "):
                        continue
                    data = line[6:]
                    if data == "[DONE]":
                        break
                    try:
                        chunk = json.loads(data)
                    except json.JSONDecodeError:
                        continue

                    now = time.time()
                    if first_token_time is None:
                        first_token_time = now
                        m.first_token_ts = first_token_time

                    choices = chunk.get("choices", [])
                    for c in choices:
                        delta = c.get("delta", {})
                        if delta.get("content"):
                            token_count += 1
                            m.token_timestamps.append(now)

                    last_token_time = now
            else:
                # Single JSON response. We can't see per-token timing here, so
                # TTFT collapses to total_time and TPOT is total / token_count.
                # Better than reporting zeros.
                body = await resp.read()
                now = time.time()
                first_token_time = now
                last_token_time = now
                try:
                    chunk = json.loads(body)
                except json.JSONDecodeError:
                    chunk = {}
                for c in chunk.get("choices", []):
                    msg = c.get("message", {})
                    content = msg.get("content")
                    if not content:
                        # /v1/completions-style fallback
                        content = c.get("text")
                    if content:
                        # Token count from usage if available, else rough split.
                        usage = chunk.get("usage", {}) or {}
                        token_count = int(
                            usage.get("completion_tokens", 0)
                        ) or len(content.split())
                        if token_count:
                            m.token_timestamps.append(now)

        m.last_token_ts = last_token_time
        m.input_tokens = prompt.get("input_tokens", 0)
        m.output_tokens = token_count
        m.total_time_ms = (last_token_time - m.start_ts) * 1000.0
        m.ttft_ms = (first_token_time - m.start_ts) * 1000.0 if first_token_time else 0.0

        if token_count > 1:
            m.tpot_ms = m.total_time_ms / token_count
        elif token_count == 1:
            m.tpot_ms = m.ttft_ms
        else:
            m.tpot_ms = 0.0

        if m.total_time_ms > 0:
            m.throughput_tok_s = token_count / (m.total_time_ms / 1000.0)

    except Exception as e:
        m.error = str(e)

    return m


async def run_suite(
    base_url: str,
    engine: str,
    model: str,
    suite_name: str,
    corpus_dir: str,
    concurrency: int,
    trace_file: str | None,
) -> dict[str, Any]:
    """Run a full suite and return aggregated metrics."""
    prompts = load_corpus(corpus_dir, suite_name)
    if not prompts:
        return {"error": f"No prompts found for suite {suite_name}"}

    metrics: list[RequestMetrics] = []
    connector = aiohttp.TCPConnector(limit=concurrency * 2)
    timeout = aiohttp.ClientTimeout(total=300)

    async with aiohttp.ClientSession(connector=connector, timeout=timeout) as session:
        if suite_name == "sharegpt":
            # Run with concurrency levels
            for level in [1, 4, 16]:
                # Filter prompts for this level
                level_prompts = [p for p in prompts if p.get("concurrency", 1) == level]
                if not level_prompts:
                    level_prompts = prompts

                sem = asyncio.Semaphore(level)

                async def bounded(req: dict[str, Any], cid: int) -> RequestMetrics:
                    async with sem:
                        return await run_single_request(session, base_url, engine, model, req, cid)

                tasks = [bounded(p, i) for i, p in enumerate(level_prompts)]
                results = await asyncio.gather(*tasks)
                for r in results:
                    r.suite = f"sharegpt-{level}x"
                metrics.extend(results)
        else:
            # Sequential or limited concurrency for synthetic
            sem = asyncio.Semaphore(concurrency)

            async def bounded(req: dict[str, Any], cid: int) -> RequestMetrics:
                async with sem:
                    return await run_single_request(session, base_url, engine, model, req, cid)

            tasks = [bounded(p, i) for i, p in enumerate(prompts)]
            results = await asyncio.gather(*tasks)
            metrics.extend(results)

    # Write per-request trace
    if trace_file:
        os.makedirs(os.path.dirname(trace_file) or ".", exist_ok=True)
        with open(trace_file, "a") as f:
            for m in metrics:
                f.write(json.dumps({
                    "prompt_id": m.prompt_id,
                    "engine": m.engine,
                    "model": m.model,
                    "suite": m.suite,
                    "input_tokens": m.input_tokens,
                    "output_tokens": m.output_tokens,
                    "ttft_ms": m.ttft_ms,
                    "tpot_ms": m.tpot_ms,
                    "total_time_ms": m.total_time_ms,
                    "throughput_tok_s": m.throughput_tok_s,
                    "error": m.error,
                    "start_ts": m.start_ts,
                    "first_token_ts": m.first_token_ts,
                    "last_token_ts": m.last_token_ts,
                }) + "\n")

    # Aggregate
    ok_metrics = [m for m in metrics if m.error is None]
    errors = [m.error for m in metrics if m.error is not None]

    def percentiles(values: list[float]) -> dict[str, float]:
        if not values:
            return {"p50": 0.0, "p95": 0.0, "p99": 0.0}
        s = sorted(values)
        n = len(s)
        def p(pct: float) -> float:
            idx = int((pct / 100.0) * (n - 1))
            return s[idx]
        return {"p50": p(50), "p95": p(95), "p99": p(99)}

    ttft_values = [m.ttft_ms for m in ok_metrics]
    tpot_values = [m.tpot_ms for m in ok_metrics]
    throughput_values = [m.throughput_tok_s for m in ok_metrics]
    total_times = [m.total_time_ms for m in ok_metrics]
    input_tokens = [m.input_tokens for m in ok_metrics]
    output_tokens = [m.output_tokens for m in ok_metrics]

    total_output = sum(output_tokens)
    wall_time_s = sum(total_times) / 1000.0 if total_times else 0.0

    return {
        "engine": engine,
        "model": model,
        "suite": suite_name,
        "requests_total": len(metrics),
        "requests_ok": len(ok_metrics),
        "requests_error": len(errors),
        "errors": errors[:5],
        "ttft_ms": percentiles(ttft_values),
        "tpot_ms": percentiles(tpot_values),
        "throughput_tok_s": percentiles(throughput_values),
        "total_throughput_tok_s": total_output / wall_time_s if wall_time_s > 0 else 0.0,
        "wall_time_s": wall_time_s,
        "total_input_tokens": sum(input_tokens),
        "total_output_tokens": total_output,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Benchmark runner")
    parser.add_argument("--engine", required=True, choices=["rullur", "vllm", "sglang", "max"])
    parser.add_argument("--model", required=True, help="Model ID")
    parser.add_argument("--base-url", default="http://localhost:8000", help="Server base URL")
    parser.add_argument("--suite", required=True, help="Comma-separated suites (synthetic,sharegpt)")
    parser.add_argument("--corpus", required=True, help="Path to benchmark-corpus directory")
    parser.add_argument("--output", required=True, help="JSON output path")
    parser.add_argument("--trace", default=None, help="Per-request JSONL trace path")
    parser.add_argument("--concurrency", type=int, default=1, help="Max concurrent requests")
    args = parser.parse_args()

    suites = [s.strip() for s in args.suite.split(",")]
    results: list[dict[str, Any]] = []

    for suite in suites:
        result = asyncio.run(run_suite(
            base_url=args.base_url,
            engine=args.engine,
            model=args.model,
            suite_name=suite,
            corpus_dir=args.corpus,
            concurrency=args.concurrency,
            trace_file=args.trace,
        ))
        results.append(result)

    # Load version metadata if available
    versions: dict[str, Any] = {}
    versions_file = os.environ.get("VERSION_FILE", "")
    if versions_file and os.path.exists(versions_file):
        try:
            with open(versions_file) as f:
                versions = json.load(f)
        except Exception:
            pass

    os.makedirs(os.path.dirname(args.output) or ".", exist_ok=True)
    output = {
        "engine": args.engine,
        "model": args.model,
        "versions": versions,
        "suites": results,
    }
    with open(args.output, "w") as f:
        json.dump(output, f, indent=2)

    print(f"Wrote results to {args.output}")


if __name__ == "__main__":
    main()
