#!/usr/bin/env python3
"""diff_dump_vs_ref.py — align live DUMP_ACT lines against the numpy reference.

Parses `DUMP_ACT op=… norm=… head=[…]` lines from a serving log (produced by
RULLUR_DUMP_ACTIVATIONS=1, executor.rs) and prints them next to the numpy
reference per-op L0 norms (from gpuemu/diff_qwen_forward.py, rotate_half path).
The FIRST op whose live norm differs materially from the reference is the 3rd
Qwen bug (D035).

Usage: python3 diff_dump_vs_ref.py <serving-log-or-onstart.log>
"""
import re
import sys

# Reference L0 per-op norms from the coherent numpy rotate_half forward
# (gpuemu/diff_qwen_forward.py on Qwen2.5-0.5B, prompt "The capital of France is").
# These are the FIRST-LAYER values; the live dump's first ~10 ops should track them.
REF = {
    "embeddings": 0.898453,
    "attn_norm (rmsnorm)": 7.675357,
    "q_proj+bias": 530.305670,
    "k_proj+bias": 821.730524,
    "v_proj+bias": 0.624372,
    "q_rope": 530.305670,   # == q_proj (rotation preserves norm) — key invariant
    "k_rope": 821.730524,   # == k_proj
    "attn_pre_oproj": 1.386594,
    "attn_out (o_proj)": 0.873806,
    "mlp_out": 14.565899,
}

DUMP_RE = re.compile(
    r"DUMP_ACT op=(\S+) idx=(\d+) out_tid=\S+ dims=(\[[^\]]*\]) norm=([0-9.eE+-]+) head=(\[[^\]]*\])"
)


def main() -> int:
    if len(sys.argv) < 2:
        print("usage: diff_dump_vs_ref.py <log>", file=sys.stderr)
        return 2
    lines = open(sys.argv[1], errors="replace").read().splitlines()
    dumps = []
    for ln in lines:
        m = DUMP_RE.search(ln)
        if m:
            dumps.append({
                "op": m.group(1), "idx": int(m.group(2)),
                "dims": m.group(3), "norm": float(m.group(4)), "head": m.group(5),
            })
    if not dumps:
        print("No DUMP_ACT lines found. Was RULLUR_DUMP_ACTIVATIONS=1 set + the "
              "dump-hook binary (2019a67+) used?", file=sys.stderr)
        return 1

    print(f"Found {len(dumps)} DUMP_ACT ops (first forward). First ~12:\n")
    print(f"{'idx':>3} {'op':<22} {'dims':<22} {'live_norm':>14}  head[:3]")
    print("-" * 90)
    for d in dumps[:12]:
        print(f"{d['idx']:>3} {d['op']:<22} {d['dims']:<22} {d['norm']:>14.6f}  {d['head'][:40]}")

    print("\nReference L0 per-op norms (coherent numpy rotate_half):")
    for k, v in REF.items():
        print(f"    {k:<22} {v:>14.6f}")

    print("\n>>> Match the live ops to the reference IN ORDER. The first op whose")
    print(">>> live norm departs from the reference (esp. the q_rope==q_proj")
    print(">>> norm-preservation invariant, or attn_pre_oproj/attn_out) is the bug.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
