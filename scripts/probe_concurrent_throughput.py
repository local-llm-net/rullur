#!/usr/bin/env python3
"""probe_concurrent_throughput.py — measure batch>1 AGGREGATE decode throughput.

The D025-D029 decode investigation established:
  - decode TPOT is GPU-kernel-bound (~5.5ms, ~400 small GEMV kernels; D028).
  - fuses do NOT help (D029, ≤3% kernel_us, within noise).
  - batch>1 helps PER-FORWARD (D027: batch=2 is 1.12× the batch=1 forward time →
    1.79× cheaper per token post-buffer-pool).
  - BUT the synthetic/sharegpt bench only sustains batch=1/2 (the fuse-ON cell's
    PROF_DECODE had 876 batch=1 + 124 batch=2, ZERO batch=3/4), so the per-forward
    win is NOT realized as AGGREGATE throughput by the default bench workload.

This probe forces a DENSE concurrent-decode workload (N long-decode requests fired
at the same instant) so the scheduler packs up to `gpu_max_batch` into one batch.
It runs two phases against the SAME live server and compares aggregate tok/s:

  1. SEQUENTIAL — N requests one-at-a-time (batch=1 the whole time). This is the
     batch=1 aggregate-throughput baseline.
  2. CONCURRENT — all N requests at once. The scheduler packs up to
     `gpu_max_batch` decode requests per step → the batched CUDA path. This is the
     batch>1 aggregate-throughput path under test.

  aggregate_tok_per_s = total_output_tokens / wall_time_of_phase
  throughput_multiplier = aggregate_concurrent / aggregate_sequential

If the multiplier is >> 1 (e.g. ~3× at batch=4), batch>1 is a realized throughput
win → operators flip `gpu_max_batch` + `RULLUR_BUFFER_POOL=1` for throughput (the
vLLM-parity throughput milestone). If ~1, the kernel/scheduler doesn't scale to
batch=N → the varlen kernel (D023) is the needed increment.

Greedy (temperature=0), long max_tokens (default 256) so decode runs many steps
and the requests overlap. Uses only the stdlib (runs in the bare pytorch
container without the bench venv). Mirrors verify_batched_decode.py's
chat_completion + ThreadPoolExecutor.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

# Long, varied prompts so prefills finish and the decodes overlap for many
# steps (forcing the scheduler to pack N concurrent decode requests).
PROMPTS = [
    "Write a detailed step-by-step explanation of how the water cycle works, "
    "covering evaporation, condensation, precipitation, and collection.",
    "Explain the concept of recursion in programming with two concrete "
    "examples, and describe when recursion is preferable to iteration.",
    "Describe the major causes and effects of the Industrial Revolution, "
    "including at least three specific technological innovations.",
    "Write a short story about a robot learning to paint, including its "
    "thoughts, its first attempts, and a moment of realization.",
    "Explain how a CPU executes an instruction, from fetch through decode, "
    "execute, and writeback, mentioning the role of registers and the ALU.",
    "Compare and contrast TCP and UDP, describing at least four differences "
    "and giving an example application well-suited to each.",
    "Describe the process of photosynthesis in detail, including the light "
    "reactions and the Calvin cycle, and why it matters for life on Earth.",
    "Explain the theory of supply and demand in economics, including how "
    "equilibrium price is reached and what shifts a demand curve.",
]


def chat_completion(base_url: str, model: str, prompt: str, max_tokens: int) -> tuple[int, str]:
    """POST /v1/chat/completions (stream=False). Return (completion_tokens, text)."""
    payload = json.dumps(
        {
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "stream": False,
        }
    ).encode("utf-8")
    req = urllib.request.Request(
        f"{base_url}/v1/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=600) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    choices = data.get("choices", [])
    if not choices:
        raise RuntimeError(f"no choices in response: {json.dumps(data)[:300]}")
    msg = choices[0].get("message", {})
    content = msg.get("content")
    if content is None:
        content = choices[0].get("text", "")
    usage = data.get("usage", {}) or {}
    toks = int(usage.get("completion_tokens", 0))
    return toks, (content or "")


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", required=True)
    ap.add_argument(
        "--concurrency",
        type=int,
        default=int(os.environ.get("RULLUR_GPU_MAX_BATCH", "4") or "4"),
        help="Number of prompts to fire concurrently (default = RULLUR_GPU_MAX_BATCH).",
    )
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--output", default=None, help="Write JSON result here.")
    args = ap.parse_args()

    n = args.concurrency
    prompts = PROMPTS[:n]
    while len(prompts) < n:
        prompts.append(PROMPTS[len(prompts) % len(PROMPTS)])

    def run_one(idx: int) -> tuple[int, int, str]:
        toks, text = chat_completion(args.base_url, args.model, prompts[idx], args.max_tokens)
        return idx, toks, text

    # --- Phase 1: sequential (batch=1 aggregate baseline) ---
    print(f"[thruput] sequential phase: {len(prompts)} prompts one-at-a-time (batch=1)")
    t0 = time.perf_counter()
    seq_tokens = 0
    seq_results: dict[int, tuple[int, str]] = {}
    for i in range(len(prompts)):
        idx, toks, text = run_one(i)
        seq_results[idx] = (toks, text)
        seq_tokens += toks
    t_seq = time.perf_counter() - t0
    agg_seq = seq_tokens / t_seq if t_seq > 0 else 0.0
    print(f"  sequential: {seq_tokens} tok / {t_seq:.2f}s = {agg_seq:.1f} tok/s")

    # --- Phase 2: concurrent (batch>1 aggregate path) ---
    print(f"[thruput] concurrent phase: {len(prompts)} prompts at once (batch up to {n})")
    t0 = time.perf_counter()
    conc_tokens = 0
    conc_results: dict[int, tuple[int, str]] = {}
    with ThreadPoolExecutor(max_workers=n) as pool:
        for idx, toks, text in pool.map(run_one, range(len(prompts))):
            conc_results[idx] = (toks, text)
            conc_tokens += toks
    t_conc = time.perf_counter() - t0
    agg_conc = conc_tokens / t_conc if t_conc > 0 else 0.0
    print(f"  concurrent: {conc_tokens} tok / {t_conc:.2f}s = {agg_conc:.1f} tok/s")

    multiplier = agg_conc / agg_seq if agg_seq > 0 else 0.0
    verdict = (
        f"batch>1 aggregate throughput x{multiplier:.2f} "
        f"({'WIN' if multiplier >= 1.5 else 'NO-WIN (<1.5x)'})"
    )
    print(f"[thruput] {verdict}")

    result = {
        "probe": "probe_concurrent_throughput",
        "model": args.model,
        "concurrency": n,
        "max_tokens": args.max_tokens,
        "sequential": {"tokens": seq_tokens, "wall_s": t_seq, "tok_per_s": agg_seq},
        "concurrent": {"tokens": conc_tokens, "wall_s": t_conc, "tok_per_s": agg_conc},
        "throughput_multiplier": multiplier,
        "verdict": verdict,
    }
    if args.output:
        with open(args.output, "w") as f:
            json.dump(result, f, indent=2)
        print(f"[thruput] wrote {args.output}")
    return 0


if __name__ == "__main__":
    sys.exit(main())