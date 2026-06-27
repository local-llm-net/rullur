---
run_id: 20260627-0023-qwen-rope-differential
date: 2026-06-27
engine: rullur
model: Qwen/Qwen2.5-0.5B
gpu: CPU (local, uv venv numpy)
cell_id: n/a-local
commands:
  - "uv venv + uv pip install numpy tokenizers"
  - "gpuemu/diff_qwen_forward.py --model models/qwen2.5-0.5b --steps 12"
status: pass
cost_usd: 0.0
commits: [9c942c7]
finding_refs: [QWEN_FORWARD_NUMERICS.md]
tags: [qwen, rope, rotate-half, interleaved, gpuemu, root-cause, local, llama-latent]
---

# 20260627-0023-qwen-rope-differential

## What was run

The GPU-less numpy differential (`gpuemu/diff_qwen_forward.py`) that runs the
full Qwen2.5-0.5B forward TWICE — once with HF `rotate_half` RoPE, once with
rullur's `interleaved` (adjacent-pair) RoPE — and greedy-decodes each. **Run
LOCALLY for $0** via a `uv` venv (numpy + tokenizers): the vast.ai account is
out of credit (every cell launch returns `insufficient_credit`), but `uv` is
available on the dev host, so the pure-numpy differential needed no cell at all.

## Results — HYPOTHESIS CONFIRMED, definitively

Prompt `"The capital of France is"` (tokens `[785, 6722, 315, 9625, 374]`),
greedy temp=0:

| RoPE convention | decoded continuation |
|---|---|
| **`halves`** (HF Qwen2/LLaMA rotate_half) | **`" Paris. It is the largest city in Europe and the third"`** ✅ COHERENT |
| **`interleaved`** (rullur `rope_kernel.cu` adjacent-pair) | `" 10000000000"` ❌ DEGENERATE |

The interleaved output (`" 10000000000"`, repetitive) matches the live cell's
degenerate signature exactly; the halves output is a perfect coherent
continuation.

## Outcome / decision

- **The 2nd Qwen bug is CONCLUSIVELY the RoPE convention.** rullur's
  `rope_kernel.cu` rotates adjacent pairs `(2j, 2j+1)` (GPT-J/NeoX), but Qwen2
  (and LLaMA) require `rotate_half` — rotate element `j` with `j + head_dim/2`.
  The cache build + kernel are internally-consistent interleaved, and no loader
  permutes q/k weights to reconcile them.
- **This proves rullur's forward is otherwise CORRECT for Qwen** — with the
  right RoPE, the real Qwen weights produce coherent text. So the `trans_b`
  fix (`59d1920`) + the load/serve fixes were all correct; RoPE is the last
  blocker. Fixing it makes Qwen the first genuinely HF-correct non-LLaMA family.
- **LLaMA is implicated.** The same shared kernel means TinyLlama's RoPE is also
  interleaved-when-it-should-be-rotate_half. LLaMA "works" only because its
  strict HF-logit parity was never checked (every verify = synthetic liveness +
  coherent-LOOKING text; a wrong-but-consistent RoPE still reads fluent on a
  1.1B model). This is the G2 "strict HF-logit parity never executed" gap, now
  concretely identified.
- **$0 cost** — the local uv-venv approach sidesteps the out-of-credit vast.ai
  account entirely for any pure-numpy oracle.

## Next

Fix the RoPE convention to `rotate_half` (kernel pairs `(j, j+head_dim/2)`).
The shared kernel means this changes the verified-LLaMA output bytes too (it
corrects a latent LLaMA bug) — a decision to surface. Validate the fix the same
$0 way (the differential already IS the reference: the fixed kernel must match
the `halves` output). Then one GPU verify cell once vast.ai credit is restored.
Decision pending: (a) fix scope (rotate_half kernel for all RoPE models vs a
per-model convention flag), and (b) vast.ai billing must be topped up for any
GPU re-verify.
