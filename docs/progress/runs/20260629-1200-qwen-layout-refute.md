---
run_id: 20260629-1200-qwen-layout-refute
date: 2026-06-29
engine: n/a
model: Qwen/Qwen2.5-0.5B
gpu: CPU (dev host)
commands:
  - "uv run python gpuemu/diff_qwen_layout.py --model ../models/qwen2.5-0.5b --prompt 'The capital of France is' --steps 8"
status: pass
cost_usd: 0.0
commits: [c1765aa]
finding_refs: [QWEN_FORWARD_NUMERICS.md]
tags: [qwen, rope, layout, d035, local-oracle, uv-venv, $0]
---

# 20260629-1200-qwen-layout-refute

## What was run

Local ($0) test of D035's leading hypothesis for the 3rd Qwen bug: that the live
forward applies RoPE to a Q/K tensor LAYOUT the numpy oracle doesn't capture
(numpy reshapes to `[seq, heads, head_dim]`, so it's blind to a layout bug). A
new layout-faithful oracle (`gpuemu/diff_qwen_layout.py`) applies RoPE to the
flat `[seq, hidden]` buffer using the CUDA kernel's EXACT index formula
(`base_idx = ((b*seq+s)*num_heads + head)*head_dim`), without reshaping. Run in
a `uv venv` on the dev host (numpy + tokenizers, no GPU).

## Results

| Mode | Output | Notes |
|---|---|---|
| `reshape_halves` (D034 control) | ` Paris. It is the largest city in` | ids `[12095,13,1084,374,279,7772,3283,304]` |
| `flat_halves` (kernel-exact index) | ` Paris. It is the largest city in` | **identical** to control |
| `flat_interleaved` | ` 1000000` | garbage (as before) |

Supplementary fp32-precision test (forward in fp32 instead of fp64): also
returned the identical " Paris" ids → precision ruled out too.

## Outcome / decision

**D035's layout hypothesis is REFUTED.** The flat index math is identical to the
reshaped rotate_half — `base_idx` equals `(b*seq+s)*hidden + head*head_dim`
since `hidden = num_heads*head_dim`. Layout is NOT the 3rd bug.

The 3rd Qwen bug is in a **GPU kernel execution**, not the graph specification:
the numpy oracle replicates the full prefill op-by-op and produces coherent text
in both fp64 and fp32, with both reshaped and flat-layout RoPE. The live binary's
first prefill token is wrong (`/` ≠ ` Paris`), so the bug is in how a GPU kernel
executes one op differently from numpy. Remaining suspects: GQA flash kernel,
BiasAdd CUDA arm, RmsNorm. See DECISIONS D036.

## Next

The on-device activation dump (`RULLUR_DUMP_ACTIVATIONS=1`, hook built in
`9d83150`+`00daf62`) is the decisive next step: dump the first 40 ops' L2 norms
for one prefill, diff vs `diff_dump_vs_ref.py` → first diverging op = the 3rd
bug. Requires vast.ai credit restoration (D034 noted `insufficient_credit`).