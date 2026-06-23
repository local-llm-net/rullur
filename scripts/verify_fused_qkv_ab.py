#!/usr/bin/env python3
"""Probe a running rullur server with fixed greedy prompts and save full text.

#18 fused-proj QKV verification. The cell bench (bench_runner.py) only records
per-request token counts + timing — not the generated text — so a token-count
divergence between a `RULLUR_FUSED_QKV=1` cell and a control cell cannot
distinguish two failure modes:

  (a) FP-noise argmax flip: the fused GEMM (one launch, n=q_dim+k_dim+v_dim)
      tiles differently than the 3 separate Q/K/V GEMMs, so its floating-point
      accumulation order differs; the logits are bit-different, and a near-tie
      argmax flips on some prompts. The generation shares a long common prefix
      with the control, then diverges at one token. This is "correct but not
      byte-identical" — the same kind of nondeterminism any GEMM-tiling change
      introduces — and is acceptable for an env-gated experiment.
  (b) A wiring bug (e.g. Q/K/V row-stack order mismatch with the split kernel,
      or a GQA head-grouping error): the logits are wrong from token 1, so the
      generation diverges from the very first token on every prompt.

This probe replays the exact synthetic-prompts that diverged in the bench
(synth-512-128, synth-4096-256) plus the ones that matched (synth-8192-128,
synth-prefix) and the sharegpt pair, greedy (temperature=0), and saves the
full generated text + finish_reason per prompt. The A/B driver runs this once
against a fused server and once against a control server on the SAME instance
(= same model weights, same GPU), then diffs. A shared-prefix-then-flip → (a);
diverge-from-token-1 → (b).

Stdlib-only so it runs in the bare pytorch container without the bench venv.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import urllib.error
import urllib.request

# Fixed prompts matching the synthetic + sharegpt corpus (greedy, deterministic).
# max_tokens mirrors the corpus so capped-vs-EOS behavior is reproduced.
PROMPTS = [
    {"id": "synth-512-128", "prompt": "Summarize the following article in three sentences:\n\nArtificial intelligence",
     "max_tokens": 128},
    {"id": "synth-4096-256", "prompt": "You are reading a long technical document. Answer the question at the ",
     "max_tokens": 256},
    {"id": "synth-8192-128", "prompt": "Read the very long document and answer the question.\n\n[Very long docum",
     "max_tokens": 128},
    {"id": "synth-prefix", "prompt": "Prefix test: The quick brown fox jumps over the lazy dog. [repeated 50",
     "max_tokens": 64},
    {"id": "sharegpt-1x-0", "prompt": "Trace 0", "max_tokens": 128},
]


def chat_completion(base_url: str, model: str, prompt: str, max_tokens: int) -> dict:
    """POST /v1/chat/completions (stream=False); return text + finish_reason."""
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
    with urllib.request.urlopen(req, timeout=300) as resp:
        data = json.loads(resp.read().decode("utf-8"))
    choices = data.get("choices", [])
    if not choices:
        return {"text": "", "finish_reason": "no_choices", "error": json.dumps(data)[:300]}
    ch = choices[0]
    content = ch.get("message", {}).get("content")
    if content is None:
        content = ch.get("text", "")
    return {"text": content or "", "finish_reason": ch.get("finish_reason")}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base-url", default="http://127.0.0.1:8000")
    ap.add_argument("--model", required=True)
    ap.add_argument("--tag", required=True, help="label for the output file (e.g. fused / control)")
    ap.add_argument("--output-dir", default="/tmp/ab", help="write <tag>.json here")
    args = ap.parse_args()

    os.makedirs(args.output_dir, exist_ok=True)
    out = {"tag": args.tag, "model": args.model, "base_url": args.base_url, "prompts": []}
    for p in PROMPTS:
        r = chat_completion(args.base_url, args.model, p["prompt"], p["max_tokens"])
        entry = {"id": p["id"], "max_tokens": p["max_tokens"], "prompt": p["prompt"],
                 "text": r["text"], "finish_reason": r.get("finish_reason"),
                 "n_chars": len(r["text"])}
        if "error" in r:
            entry["error"] = r["error"]
        out["prompts"].append(entry)
        print(f"[{args.tag}] {p['id']:18} finish={r.get('finish_reason'):>12} chars={len(r['text']):>5}")

    path = os.path.join(args.output_dir, f"{args.tag}.json")
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"[{args.tag}] wrote {path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())