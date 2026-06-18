---
run_id: 20260618-2345-tl-slotsfix-verify
date: 2026-06-18
engine: rullur
model: TinyLlama/TinyLlama-1.1B-Chat-v1.0
gpu: RTX-4090 (sm_89)
driver_cuda: "550.120 / 12.4"
cell_id: tinyllama-1.1b:rullur:4090
commands:
  - "scripts/run_cell.py --cell-id tinyllama-1.1b:rullur:4090 --hf-name TinyLlama/TinyLlama-1.1B-Chat-v1.0 --tier 4090 --engines rullur --max-dph 0.60 --hard-cap-usd 2.00 --run-id 20260618-2345-tl-slotsfix-verify"
status: pass
cost_usd: 0.056
commits: [3beec3f, 85e5d2e]
finding_refs: [KV_CACHE_OUT_OF_SLOTS_LOG_FLOOD.md, CHUNKED_COMPLETE_HITS_UNDRIVEN_BATCHER.md]
tags: [chunked-scheduler, gpu_max_batch, kv-cache, logging, parity, regression]
---

# 20260618-2345-tl-slotsfix-verify

## What was run

TinyLlama-1.1B verify cell on the **`85e5d2e`** snapshot (HEAD; includes the
`3beec3f` fix that caps `ChunkedPrefillScheduler` to `gpu_max_batch`). Purpose:
confirm the "CUDA KV cache out of slots" ERROR flood is gone and generation is
regression-free. 4090, sm_89, capture OFF (`RULLUR_DISABLE_CUDA_GRAPH=1` is the
`run_cell.py` default). Instance 41573189 ($0.056 billed — fast run).
Binary `rullur-cuda-release-85e5d2e.tar.gz` (newest by mtime, pulled by the cell).

## Results

| Suite     | Engine | OK/Total | TTFT p50 | TPOT p50 | Throughput p50 | input tok | output tok | wall (s) | errors |
|-----------|--------|---------:|---------:|---------:|---------------:|----------:|----------:|---------:|-------:|
| synthetic | rullur | 5/5      | 85.1 ms  | 7.83 ms  | 121.1 tok/s   | 13952     | 567       | 4.45     | 0      |
| sharegpt  | rullur | 6/6      | 29.6 ms  | 7.37 ms  | 68.0 tok/s    | 0         | 508       | 4.68     | 0      |

Load clean (~17s): `Loaded 201 weight tensors`, `KV cache initialized
batch=1 dtype=BF16`, `Inferred model config: 22 layers, 32 heads, 4 kv_heads,
head_dim=64, hidden=2048, vocab=32000, 22 layer boundaries found`,
`GPU-resident KV cache initialized: 22 layers, batch=1, seq_len=2048,
dtype=BF16`, `✓ Model loaded successfully!`, `/health/ready` 200.

## Fix confirmed active on the live path

The `3beec3f` cap is a scheduler-side change with no log marker of its own, so
the confirmation is the **absence** of the flood + regression-free generation:

- **`grep -c "out of slots" onstart.log` = 0** (was 682,541 on `bfb0555`).
- **onstart.log is 45 KB / 492 lines** (was 197 MB / 682,541 lines — ~1400×
  smaller). The flood is gone at the source.
- synthetic **5/5, 0 errors**, 13952 real input + 567 real output tokens
  (regression-free vs `20260618-1318-tl-inputids-verify`: 5/5, TTFT 78 ms,
  TPOT 7.5 ms — within noise).
- sharegpt **6/6, 0 errors** — an **improvement** over `20260618-1833-tl-
  decodebatch-regress` (2/6, 4 empty-string errors). Strong evidence the
  sharegpt empty-string issue was a symptom of the over-scheduling: a
  waiting request's decode was intermittently starved by the
  `reset_request_state(rid)?` short-circuit (the 2nd request in the
  over-packed batch errored every step, and under `HashMap`-random iteration
  the slot-holder itself was sometimes the one dropped), producing empty
  output. With the cap forcing clean 1-at-a-time serialization, every request
  decodes fully. (sharegpt `total_input_tokens: 0` is a pre-existing harness
  counting quirk, unchanged.)

## New finding surfaced — `CHUNKED_COMPLETE_HITS_UNDRIVEN_BATCHER.md` (P3)

With the flood gone, 19 one-shot `Step error: Backend error: Request
RequestId(N) not found` lines are now visible (was 682,541; these 19 were
buried under the out-of-slots lines). One per request_id 1..19, at completion
time (22:53:29→52), **not a flood**. Source: `block_manager.rs:152,189` /
`scheduler.rs:248,271,289` — `ContinuousBatcher` lookups (`get_block_table` /
`update_request` / `complete_request`). On the chunked path,
`add_request_tokens` enqueues the request in **both** `ContinuousBatcher.waiting`
**and** `ChunkedPrefillScheduler.waiting_prefill`, but only the chunked
scheduler is ever driven (`step.rs:42-48`). So the request is never moved from
`batcher.waiting` to `batcher.running`; when `complete_request_with_tokens`
calls into the batcher, its `running` lookup misses → "not found". Non-fatal
(the request DID complete — 200 response, real tokens); pre-existing teardown
noise, **not a regression** from the cap (the cap only limits how many the
chunked scheduler packs, not the complete path). Filed P3 separately — worth
fixing for log hygiene + so it stops masking real errors now that the flood
is gone, but out of scope for the slots fix.

## Outcome / decision

**`KV_CACHE_OUT_OF_SLOTS_LOG_FLOOD.md` → Closed by `3beec3f` (verified GPU
2026-06-18, this run).** The root cause was a scheduler over-scheduling bug
(`ChunkedPrefillScheduler` had no request-count cap; the `gpu_max_batch` clamp
reached `ContinuousBatcher` but not the chunked path), not logging hygiene.
The fix caps the chunked scheduler to `gpu_max_batch`; under the default 1
the batch holds one request, matching the 1-slot KV cache, and the "out of
slots" error cannot fire. Verified: flood 682,541→0, log ~1400× smaller,
synthetic 5/5 + sharegpt 6/6 (the cap also cleared the sharegpt empty-string
issue). This is the scheduler-side half of "don't schedule >1 request into a
1-slot cache"; the kernel-side half (per-batch `seq_lens`, D011 step 3) remains.

## Next

- D011 step 3 (Paged-KV bridge / per-batch `seq_lens` + `batch_idx`) remains
  the keystone for raising `gpu_max_batch` >1.
- `CHUNKED_COMPLETE_HITS_UNDRIVEN_BATCHER.md` (P3) — make the chunked path's
  `complete_request_with_tokens` not call into the never-driven
  `ContinuousBatcher` (or make the batcher's `complete_request` tolerant of a
  request that's only in `waiting`), so the 19 one-shot "not found" lines go
  away. Cheap; logging hygiene.