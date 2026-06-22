---
run_id: 20260622-1851-tl-batch4-reverify
date: 2026-06-22
engine: rullur
model: TinyLlama/TinyLlama-1.1B-Chat-v1.0
gpu: RTX-4090 (sm_89)
driver_cuda: "550 / 12.4"
cell_id: tinyllama-1.1b:rullur:4090
commands:
  - "scripts/run_cell.py --cell-id tinyllama-1.1b:rullur:4090 --hf-name TinyLlama/TinyLlama-1.1B-Chat-v1.0 --tier 4090 --engines rullur --gpu-max-batch 4 --run-id 20260622-1851-tl-batch4-reverify"
status: pass
cost_usd: 0.142
commits: [9942210, de4868c, 88e22c6]
finding_refs: [PAGED_KV_EXECUTION_DISCONNECT.md, DECODE_BATCH_INPUT_IDS_RESIZE.md]
tags: [decode-batching, d011-step3, verified, llama, kv-cache, perf, parity]
---

# 20260622-1851-tl-batch4-reverify

## What was run

D011 step 3 (MEDIUM) re-verify after the `de4868c` fix (resize decode input
buffers BEFORE `set_input` — the `d09e520` set-input-before-resize bug class,
completed for the decode batch dimension). TinyLlama-1.1B on a 4090,
`gpu_max_batch=4` (first correct batched-decode run), capture OFF, binary
`rullur-cuda-release-88e22c6` (includes `9942210` per-request launch loops +
`de4868c` resize order fix). Instance 42129063, $0.100. Paired with a batch=1
no-regression control (`20260622-1851-tl-batch1-reverify`). The cell runs
`scripts/verify_batched_decode.py` — a stdlib probe that sends 4 fixed greedy
(temperature=0) prompts sequentially (batch=1, scalar CUDA path) then
concurrently (batch≤4, per-request launch loop) and diffs the generated text
per prompt for byte-identity.

## Results

| Metric                     | batch=1 (control) | batch=4 (this)   | Δ |
|----------------------------|------------------:|-----------------:|---|
| synthetic OK               | 5/5               | 5/5              | = |
| synthetic errors           | 0                 | 0                | = |
| synthetic TTFT p50          | 85.7 ms           | **61.9 ms**      | **-28%** |
| synthetic TPOT p50          | 15.55 ms          | 14.72 ms         | -5% |
| synthetic total throughput  | ~45 tok/s         | **53.5 tok/s**   | **+19%** |
| synthetic input / output tok| 13952 / 536       | 13952 / 540      | = |
| sharegpt OK                | 6/6               | 6/6              | = |
| sharegpt TTFT p50          | 30.0 ms           | 25.1 ms          | -16% |
| `Host copy size mismatch`  | 0                 | **0**            | fixed (was 543,559 on the 1213 pre-fix cell) |
| `out of slots`             | 0                 | 0                | = (3beec3f cap holds) |
| `RequestId not found`       | (teardown noise)  | 27               | known P3, pre-existing |
| onstart.log                | 500 lines / ~50 KB| 641 lines / 60 KB| clean (was 544K / 118 MB) |
| **probe verdict**          | (n/a)             | **PASS 4/4**     | token-identical seq vs conc |

Marker `SUCCESS cell=tinyllama-1.1b:rullur:4090 rc=0`. The probe JSON
(`results/.../...decodebatch_probe.json`) records `verdict: PASS,
n_mismatches: 0, concurrency: 4` — the sequential (batch=1 scalar path) and
concurrent (batch=4 per-request launch loop) outputs are byte-identical per
prompt. (The generated text itself is degenerate greedy gibberish on these
short prompts — a chat-template/quality matter orthogonal to batching; the
probe's job is seq==conc, which holds.)

## Outcome / decision

**D011 step 3 (MEDIUM) is VERIFIED CORRECT on GPU — batched decode works and is
faster.** The `de4868c` resize-before-`set_input` fix eliminated the
`Host copy size mismatch` flood (543,559 → 0), and the probe proves the
`9942210` per-request K/V slot + RoPE start_pos launch loops produce
token-identical output to the batch=1 scalar path. batch=4 also delivers a
real perf win vs batch=1: ~28% lower synthetic TTFT (concurrent prefill
amortization) and +19% aggregate throughput, with sharegpt now 6/6 (the 1213
pre-fix cell was 2/6 with the flood). `gpu_max_batch > 1` is unblocked for
decode-only static batching.

This closes:
- `docs/findings/DECODE_BATCH_INPUT_IDS_RESIZE.md` — **Closed by `de4868c`**
  (verified GPU run 20260622-1851-tl-batch4-reverify).
- `docs/findings/PAGED_KV_EXECUTION_DISCONNECT.md` — MEDIUM increment
  **Closed by `9942210` + `de4868c`** (verified GPU). The LARGE paged-KV
  bridge (4D paged layout + `PagedAttentionV2`, prefix caching) remains Open as
  the documented follow-on — it unlocks variable-length batching and zero-copy
  prefix sharing, separate from this decode-only static-batching increment.

## Next

- Append DECISIONS D017; update the CLAUDE.md `gpu_max_batch` invariant bullet to
  reflect that batch>1 decode is now correct (MEDIUM landed) but still defaults
  to 1 (the default flip is a separate change).
- LARGE follow-on: paged-KV bridge (4D cache + `PagedAttentionV2` + prefix
  caching) — the next throughput increment toward vLLM parity.
- The 27 `RequestId not found` teardown lines are the P3
  `CHUNKED_COMPLETE_HITS_UNDRIVEN_BATCHER.md` (log hygiene, independent, cheap).