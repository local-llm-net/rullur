#!/usr/bin/env python3
"""probe_raw_greedy.py — raw (non-chat) greedy coherence probe.

POSTs greedy (temperature=0) completions to /v1/completions — the RAW endpoint
that calls `engine.generate(prompt)` directly with NO chat template applied
(handlers.rs:277). This isolates the model forward (decompose + execute) from
chat-template formatting, so it answers "is rullur's forward numerically
correct for this model?" independent of the chat-template detector.

CONTEXT — Qwen2.5 verify cell 20260625-155809 (`428ac99`): the 3 load/serve
blockers were fixed (290 weights loaded, 0 errors, synthetic 5/5 + sharegpt
6/6) BUT the correctness eval (which uses /v1/chat/completions) produced
degenerate output (`numel LTR numel...`). The chat-template detector had no
`qwen` arm → fell back to LLaMA-2 format for the ChatML model. That fix lands
alongside this probe. This probe is the decisive disambiguator: if the RAW
output is coherent, the forward is correct and the garbage was the chat
template; if the RAW output is also degenerate, there is a deeper numerics
bug (BiasAdd / RoPE / decode) to chase.

Greedy prompts chosen to have obviously-coherent continuations for a 0.5B
base model (recognizable English/code, NOT `numel LTR` repetition). Uses only
the stdlib (runs in the bare container without the bench venv). Mirrors
probe_concurrent_throughput.py's urllib style.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.error
import urllib.request

# (id, prompt) — greedy continuations should be coherent for a 0.5B base model.
DEFAULT_PROMPTS = [
    ("capital-fr", "The capital of France is"),
    ("count", "1, 2, 3, 4, 5,"),
    ("author", "Romeo and Juliet was written by"),
    ("fib", "def fibonacci(n):\n    "),
    ("fox", "The quick brown fox"),
    ("math", "2 + 2 ="),
]


def complete(base_url: str, model: str, prompt: str, max_tokens: int) -> tuple[str, str | None]:
    body = json.dumps(
        {
            "model": model,
            "prompt": prompt,
            "max_tokens": max_tokens,
            "temperature": 0.0,
            "top_p": 1.0,
            "stream": False,
        }
    ).encode()
    req = urllib.request.Request(
        f"{base_url.rstrip('/')}/v1/completions",
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=120) as resp:
            data = json.loads(resp.read().decode())
        choices = data.get("choices", [])
        text = choices[0].get("text", "") if choices else ""
        return text, None
    except urllib.error.HTTPError as e:
        return "", f"HTTP {e.code}: {e.read().decode()[:200]}"
    except Exception as e:  # noqa: BLE001
        return "", f"{type(e).__name__}: {e}"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--base-url", default="http://localhost:8000")
    ap.add_argument("--model", default="rullur")
    ap.add_argument("--max-tokens", type=int, default=48)
    ap.add_argument("--output", required=True)
    args = ap.parse_args()

    results = []
    for pid, prompt in DEFAULT_PROMPTS:
        text, err = complete(args.base_url, args.model, prompt, args.max_tokens)
        results.append(
            {
                "id": pid,
                "prompt": prompt,
                "generated": text,
                "error": err,
            }
        )
        flag = "ERR" if err else "ok"
        gen = text.replace("\n", "\\n")
        print(f"[{flag}] {pid}: {prompt!r} -> {gen!r}", file=sys.stderr)
        time.sleep(0.2)

    out = {
        "engine": "rullur",
        "model": args.model,
        "endpoint": "/v1/completions (raw, no chat template)",
        "temperature": 0.0,
        "results": results,
    }
    with open(args.output, "w") as f:
        json.dump(out, f, indent=2)
    print(f"Wrote raw-greedy probe results to {args.output}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())