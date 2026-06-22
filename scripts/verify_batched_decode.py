#!/usr/bin/env python3
"""Verify batched decode is token-identical to batch=1 on the SAME rullur server.

D011 step 3 verification. With `gpu_max_batch > 1`, rullur batches decode
requests (per-request launch loop in rullur-cuda) while prefill stays
serialized (step_chunked.rs iterates prefill_requests one forward call at a
time, q_batch=1). To prove the batched-decode path is correct, send a fixed set
of greedy (temperature=0) prompts two ways against the same live server:

  1. SEQUENTIAL  — one prompt at a time. The scheduler holds a single decode
     request, so the CUDA dispatch takes the scalar `active_batch_idx` path
     (set_decode_batch_state clears its staging for batch<=1). This is the
     reference output.
  2. CONCURRENT  — all prompts at once. The scheduler packs up to
     `--concurrency` (default = RULLUR_GPU_MAX_BATCH) decode requests into one
     batch, so the CUDA dispatch takes the per-request launch loop. This is the
     path under test.

With greedy decoding and serialized prefill, each prompt's generated text is
deterministic, so the sequential and concurrent outputs MUST be byte-identical
per prompt. Any mismatch means batched decode corrupted a request's K/V slot,
RoPE start_pos, or per-request cache length.

Exits 0 on full identity, 1 on any mismatch. Writes a JSON result to
--output (so vast_test_payload.sh uploads it with the other cell artifacts).

Uses only the stdlib so it runs in the bare pytorch container without the bench
venv.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor

# Fixed, deterministic prompts. Short + varied so prefills finish close
# together and decodes overlap in a batched step. Greedy (temperature=0) makes
# outputs deterministic.
PROMPTS = [
    "List three primary colors.",
    "What is the capital of France?",
    "Explain in one sentence what an operating system does.",
    "Write a haiku about the ocean.",
    "Name two planets in our solar system.",
    "Translate 'good morning' to Spanish and French.",
]


def chat_completion(base_url: str, model: str, prompt: str, max_tokens: int) -> str:
    """POST /v1/chat/completions (stream=False) and return the generated text."""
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
    with urllib.request.urlopen(req, timeout=180) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    # OpenAI-compatible: choices[0].message.content
    choices = data.get("choices", [])
    if not choices:
        raise RuntimeError(f"no choices in response: {json.dumps(data)[:300]}")
    msg = choices[0].get("message", {})
    content = msg.get("content")
    if content is None:
        # /v1/completions-style fallback
        content = choices[0].get("text", "")
    return content or ""


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", required=True)
    ap.add_argument(
        "--concurrency",
        type=int,
        default=int(os.environ.get("RULLUR_GPU_MAX_BATCH", "4") or "4"),
        help="Number of prompts to send concurrently (default = RULLUR_GPU_MAX_BATCH).",
    )
    ap.add_argument("--max-tokens", type=int, default=48)
    ap.add_argument("--output", default=None, help="Write JSON result here.")
    args = ap.parse_args()

    n = args.concurrency
    prompts = PROMPTS[:n]
    # If concurrency exceeds the fixed list, cycle to fill (keeps determinism).
    while len(prompts) < n:
        prompts.append(PROMPTS[len(prompts) % len(PROMPTS)])

    def run_one(idx: int) -> tuple[int, str]:
        text = chat_completion(args.base_url, args.model, prompts[idx], args.max_tokens)
        return idx, text

    # --- Phase 1: sequential (batch=1, scalar CUDA path) ---
    print(f"[verify] sequential phase: {len(prompts)} prompts, batch=1 scalar path")
    seq: dict[int, str] = {}
    for i in range(len(prompts)):
        idx, text = run_one(i)
        seq[idx] = text
        print(f"  prompt {idx}: {len(text)} chars")

    # --- Phase 2: concurrent (batch>1, per-request CUDA path) ---
    print(f"[verify] concurrent phase: {len(prompts)} prompts, batch={n} per-request path")
    conc: dict[int, str] = {}
    with ThreadPoolExecutor(max_workers=n) as pool:
        for idx, text in pool.map(run_one, range(len(prompts))):
            conc[idx] = text
            print(f"  prompt {idx}: {len(text)} chars")

    # --- Diff ---
    mismatches = []
    for i in range(len(prompts)):
        if seq[i] != conc[i]:
            mismatches.append(i)
            print(
                f"[verify] MISMATCH prompt {i}:\n"
                f"    prompt : {prompts[i][:80]!r}\n"
                f"    seq    : {seq[i][:120]!r}\n"
                f"    conc   : {conc[i][:120]!r}"
            )

    result = {
        "probe": "verify_batched_decode",
        "model": args.model,
        "concurrency": n,
        "max_tokens": args.max_tokens,
        "n_prompts": len(prompts),
        "n_mismatches": len(mismatches),
        "mismatch_indices": mismatches,
        "sequential": {str(i): seq[i] for i in range(len(prompts))},
        "concurrent": {str(i): conc[i] for i in range(len(prompts))},
        "verdict": "PASS" if not mismatches else "FAIL",
    }

    if args.output:
        with open(args.output, "w") as f:
            json.dump(result, f, indent=2)
        print(f"[verify] wrote {args.output}")

    if mismatches:
        print(f"[verify] FAIL: {len(mismatches)}/{len(prompts)} prompts differ "
              f"sequential vs concurrent")
        return 1
    print(f"[verify] PASS: {len(prompts)}/{len(prompts)} prompts token-identical "
          f"sequential (batch=1) vs concurrent (batch={n})")
    return 0


if __name__ == "__main__":
    sys.exit(main())