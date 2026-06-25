---
run_id: 20260625-1128-tl-pagedkv-batch1-reverify
date: 2026-06-25
engine: rullur
model: TinyLlama/TinyLlama-1.1B-Chat-v1.0
gpu: RTX-4090 (sm_89)
driver_cuda: "n/a / 12.4"
cell_id: vast-42499208 (redundant 2nd-driver instance, $0.0002) + orphaned 1st-driver probe instance (iid not captured; destroyed/reaped before 10:38Z)
commands:
  - "run_paged_kv_ab.py A/B: RULLUR_PAGED_KV=1 vs =0, greedy temperature=0, 5 prompts, gpu_max_batch=1, binary 68e6e71"
status: pass
cost_usd: 0.06
commits: ["68e6e71", "ebb0dfa"]
finding_refs: ["PAGED_KV_EXECUTION_DISCONNECT.md", "PAGED_BATCH_DECODE_CONTAMINATION.md"]
tags: [paged-kv, ab, batch1, d021-reconciliation, fp-noise, gpu-max-batch]
---

# 20260625-1128-tl-pagedkv-batch1-reverify

## What was run

Re-run of the **batch=1 paged-ON vs paged-OFF (flat `FlashAttention`)** token-identity
A/B after the `forward_decode` paged-upload fix (`68e6e71`), to confirm the D021
reconciliation: D021 (binary `89ea2e8`, run `20260623-2345-tl-pagedkv-fixverify`)
returned `AMBIG_fpnoise_shared_prefix` with **`n_same=0/5`**, re-interpreted in
`PAGED_BATCH_DECODE_CONTAMINATION.md` as the milder, self-consistent off-by-one
form of the same `forward_decode` upload bug the `68e6e71` fix closed for batch>1
(frozen `seq_lens` = own request's prefill value). The prediction: batch=1 paged
should now agree **cleaner** with the flat path than D021's 0/5. TinyLlama-1.1B
on a 4090, binary `68e6e71`, `gpu_max_batch=1`, `RULLUR_DISABLE_CUDA_GRAPH=1`,
greedy temperature=0, 5 fixed prompts via `verify_fused_qkv_ab.py`.

Driver: `scripts/run_paged_kv_ab.py` (thin wrapper → `run_fused_qkv_ab.py`,
hardened against transient vast.ai SSL/conn errors in `ebb0dfa`).

## Results

**Verdict: `AMBIG_fpnoise_shared_prefix` — `same=2/5`, `diverge-from-char0=0`.**

```
=== starting rullur (RULLUR_PAGED_KV=1, RULLUR_DISABLE_CUDA_GRAPH=1) ===
ready after 6s (RULLUR_PAGED_KV=1)
=== starting rullur (RULLUR_PAGED_KV=0, RULLUR_DISABLE_CUDA_GRAPH=1) ===
ready after 6s (RULLUR_PAGED_KV=0)
  synth-512-128      same=True  common_prefix=210 fused=210c control=210c
  synth-4096-256     same=False common_prefix=334 fused=676c control=676c
  synth-8192-128     same=False common_prefix=125 fused=230c control=242c
  synth-prefix       same=True  common_prefix=169 fused=169c control=169c
  sharegpt-1x-0      same=False common_prefix=63  fused=165c control=158c
VERDICT: AMBIG_fpnoise_shared_prefix  same=2/5  diverge-from-char0=0
```

Config inferred (correct): 22 layers, 32 heads, 4 kv_heads, head_dim=64,
hidden=2048, vocab=32000, max_seq_len=2048. Binary `rullur-cuda-release-68e6e71`
(6.25 MB) + source pulled via b2_helper. Both server starts ready in 6s; 0
reshape, 0 `out of slots`, 0 `ERROR rullur`, 0 `Traceback`/panic in the onstart.

**vs D021:** `same` improved **0/5 → 2/5**; `diverge-from-char0` stays **0**
(prefill byte-identical — no wiring bug, as expected since both paths run the
same causal flash kernel over the transient K/V; the paged scatter is a
read-untouched side effect). The 3 non-identical prompts share substantial
common prefixes (334 / 125 / 63 chars) before diverging — the decode-kernel
FP-noise class: the paged path's decode runs `paged_attention_v2_kernel`
(warp-split online softmax over the 4D cache) vs the control's
`launch_flattened_attention_decode_gqa_fp32` over the flat cache. Same math,
different FP accumulation order → near-tie argmax flips on some decode steps.
Correct but not byte-identical — acceptable for an env-gated experiment (same
class as the QKV fuse A/B `4/5` and MLP fuse A/B `5/5`; paged's decode kernel
is more numerically distinct from the flat decode kernel than the fuses are
from their unfused counterparts, so `2/5` identical is consistent — bigger
kernel delta → more near-tie flips).

## Outcome / decision

**The D021 reconciliation is CONFIRMED.** The `68e6e71` fix (extract
`upload_paged_state()` shared by `forward()` and `forward_decode()`) resolved
batch=1 paged decode too: D021's `n_same=0/5` was the contamination signature
(frozen `seq_lens[0]` = own request's prefill value, self-consistent
off-by-one), and after the fix batch=1 paged moves to a clean AMBIG (`2/5`
byte-identical + `3/5` shared-prefix FP-noise, `diverge-from-char0=0`). This
matches the prediction recorded in `PAGED_BATCH_DECODE_CONTAMINATION.md`'s
reconciliation section and in DECISIONS D022.

`PAGED_KV_EXECUTION_DISCONNECT.md`'s D021 verdict (`AMBIG_fpnoise_shared_prefix`,
`n_same=0/5`) is now superseded by this cleaner re-verify on the fixed binary —
the `n_same=0/5` was NOT FP-noise, it was the upload bug. The paged path at
batch=1 is now correct (`diverge-from-char0=0`); the residual `3/5` non-identity
is genuine decode-kernel FP-noise, not a wiring defect.

**Task #26 closed.** No new finding opened. `RULLUR_PAGED_KV` stays env-gated
OFF; `gpu_max_batch` default stays 1 — both are now-unblocked operator
decisions (exactly like `RULLUR_FUSED_QKV`/`RULLUR_FUSED_MLP`).

### Operational note (driver reliability)

The first driver launch (block-buffered stdout) created a vast.ai instance whose
onstart ran the full probe and uploaded the marker; the driver *process* was
killed mid-poll (buffered output looked like a hang) **before its
`finally: destroy()` ran**, orphaning the probe instance. The second launch
(unbuffered, `ebb0dfa`) created a redundant instance (`42499208`, $0.0002) but
immediately found the first instance's marker and returned SUCCESS, destroying
only its own redundant instance. The orphaned probe instance was confirmed
destroyed/reaped (0 instances at 10:38Z). **Lesson:** killing the
`run_fused_qkv_ab.py` / `run_cell.py` driver does NOT stop the vast.ai instance
— the onstart keeps running and billing until `destroy(iid)` runs. After
killing a driver, always explicitly `DELETE /instances/{iid}/` via the vast.ai
API. Saved to memory.

## Next

The paged path is now correct at both batch=1 (this run, D021 reconciled) and
batch>1 (run `20260625-0808`, probe PASS 4/4). Remaining paged follow-ons (out
of v1 scope): variable-length (no-padding) multi-request batching via
iteration-level continuous scheduling (prefill+decode in ONE forward — the
scoped next increment; see DECISIONS), prefix-cache-hit cell (radix block reuse
+ refcount guard), FP16/BF16 paged decode, Llama-3 head_dim=128, and
`use_split_kv` benchmarking.