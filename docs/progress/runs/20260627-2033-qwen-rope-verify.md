---
run_id: 20260627-2033-qwen-rope-verify
date: 2026-06-27
engine: rullur
model: Qwen/Qwen2.5-0.5B
gpu: RTX-4090 (sm_89)
driver_cuda: "550.120 / 12.4"
cell_id: vast-qwen25-rope
commands:
  - "scripts/build_snapshot.py --phases patch --models 'Qwen/Qwen2.5-0.5B TinyLlama/...' --engines rullur"
  - "scripts/run_cell.py --cell-id vast-qwen25-rope --hf-name Qwen/Qwen2.5-0.5B --tier 4090 --offer-rank 2"
status: fail
cost_usd: 0.051
commits: [430bc57]
finding_refs: [QWEN_FORWARD_NUMERICS.md]
tags: [qwen, rope, rotate-half, surprise, contradiction, on-device-dump-needed]
---

# 20260627-2033-qwen-rope-verify

## What was run

GPU verify of the rotate_half RoPE fix (`430bc57`) on Qwen2.5-0.5B — the raw-greedy
probe was expected to return coherent English (the $0 numpy differential D034
predicted `" Paris…"`). Snapshot `430bc57` (confirmed loaded by the cell).

## Results — SURPRISE: still garbage, contradicting the local proof

Raw-greedy "The capital of France is" →
`/\n\n\n\n/)!!!!\n\n性的 billionaires consulate billionaires…` — **still
degenerate**, eval 0/8. Serves fine (synthetic 5/5, sharegpt 6/6, 0 errors).

The output **changed** vs the pre-rope-fix binary (`59d1920`: `" 10000000000"`),
so the kernel change DID take effect — but the result is still garbage, not the
predicted `" Paris"`.

## The contradiction (and why it's not a careless error)

Three facts that cannot all be consistent under "RoPE convention was the whole bug":
1. **numpy `rotate_half` forward → " Paris. It is the largest city in Europe…"**
   (re-confirmed this run; ids `[12095,13,1084,374,279,7772,3283,304]`).
2. **My new CUDA kernel provably equals HF rotate_half** — a faithful index-for-index
   port over head_dim=64, theta=1e6, vs the HF reference: `max|kernel−ref| = 0.0`.
   The unchanged `precompute_rope_cache` is consistent with it.
3. **The live binary running that exact kernel → garbage** (this run).

(1)+(2) say rotate_half is correct AND my kernel is rotate_half; (3) says the live
forward with it is still wrong. The only reconciliation: **the live forward applies
RoPE to a tensor layout that differs from my numpy model**, OR a second
transform runs that the numpy port doesn't capture. The leading suspect is a
**Q/K memory-layout assumption** in the kernel (`base_idx = ((b*seq+s)*num_heads
+head)*head_dim`, head-major contiguous head_dim) vs how the QKV GEMM actually
lays out its output. That is independent of the rotate_half-vs-interleaved axis,
which is why the numpy differential (which fixes the layout) couldn't see it.

## Outcome / decision

- **The rotate_half fix is CORRECT and is kept** — it's a real, proven bug fix
  (interleaved RoPE is wrong for HF checkpoints; the math + the kernel port both
  confirm rotate_half). It is **necessary but not sufficient**: a 3rd bug remains.
- **Do NOT burn more verify cells guessing.** The numpy oracle has done all it can
  (it fixes the layout, so it's blind to a layout bug). The decisive next step is
  an **on-device activation dump**: add a debug hook that writes Q-after-RoPE (and
  a couple of layer activations) to B2 for ONE forward, then diff against the
  numpy reference op-by-op. That pinpoints the first live op that diverges from
  the (coherent) numpy forward — without further blind rebuilds.
- LLaMA re-verify (TinyLlama on the same binary) was NOT run — deferred until the
  3rd bug is understood (the kernel change touches LLaMA too).
- Cost: $0.01 (snapshot) + $0.041 (cell) = **$0.051**. 2 stale-offer create
  failures first (transient vast.ai marketplace churn — offers taken between
  search and create; same retry-gap as task #36); rank-2 offer created. 0 orphans.

## Next

Add an on-device activation-dump hook (RULLUR_DUMP_ACTIVATIONS=1: write
Q-pre-RoPE, Q-post-RoPE, L0 attn_out, L0 mlp_out to B2 for the first forward),
re-snapshot, dump, and diff vs the numpy reference. First diverging op = the 3rd
bug. Decision pending with the user on whether to proceed with the dump hook
(a Rust change + ~$0.06 snapshot+cell) now or pause.
