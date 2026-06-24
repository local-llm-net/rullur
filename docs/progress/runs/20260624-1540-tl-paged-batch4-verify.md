---
run_id: 20260624-1540-tl-paged-batch4-verify
date: 2026-06-24
engine: rullur
model: TinyLlama-1.1B-Chat-v1.0
gpu: RTX-4090 (sm_89)
driver_cuda: "580 / 13.0"
cell_id: vast-42391409
commands:
  - "run_cell.py verify_batched_decode.py probe, RULLUR_PAGED_KV=1, RULLUR_GPU_MAX_BATCH=4, binary 05143b8"
status: partial
cost_usd: 0.031
commits: ["05143b8"]
finding_refs: ["PAGED_BATCH_DECODE_CONTAMINATION.md", "PAGED_KV_EXECUTION_DISCONNECT.md"]
tags: [paged-kv, batch-decode, contamination, gpu-max-batch]
---

# 20260624-1540-tl-paged-batch4-verify

## What was run

First GPU verify of **paged batch>1 decode** — concurrent decode of 4 requests
through the 4D paged KV cache (`RULLUR_PAGED_KV=1` + `RULLUR_GPU_MAX_BATCH=4`),
TinyLlama on a 4090, binary built from `05143b8` (the dead-method fix for
`build_graph_for_metadata` threading `gpu_max_batch` into `LlamaModel::with_max_batch`,
so the 4D paged pool + `seq_lens`/`block_tables`/`num_blocks` are sized for
max_batch=4 instead of the always-1 the deprecated `build_graph` produced).

The cell ran `scripts/verify_batched_decode.py`: 4 fixed greedy (temperature=0)
**raw, un-chat-templated** prompts, run SEQUENTIAL (batch=1, scalar
`active_batch_idx` path = reference) vs CONCURRENT (batch=4, per-request launch
loop = path under test); byte-identical per prompt = PASS. `max_tokens=48`.

## Results

- **Crash is GONE** (the `05143b8` root-cause-A fix worked): 0 reshape, 0
  `out of slots`, 0 `RequestId not found`, rc=0. Inferred config correct
  (22 layers, 32 heads, 4 kv_heads, head_dim=64, hidden=2048, vocab=32000).
- **Probe FAILED 3/4** — concurrent outputs diverge from the sequential
  reference for prompts 0,1,2; prompt 3 matched:

  | prompt | seq (reference) | concurrent (batch=4) |
  |--------|-----------------|----------------------|
  | 0 "List three primary colors." | `\n\n…\n[s:\n[s]\n[1]\n[s]\n[INSTALL]\n\n[INSTALL]\n[1]\n` | `\n\n\n\nWHERE2.\nWHERE2.\nWHERE2.…` |
  | 1 "What is the capital of France?" | `\n\n- [INS/NATION]\n\n\n[/the capital of France's:…` | `\nWHERE2.\nWHERE2.\nWHERE2.…` |
  | 2 "Explain … operating system." | `\n\n\n\n\n\n[system/system/system.…` | `\nWHERE2.\nWHERE2.\nWHERE2.…` |
  | 3 (matched) | (per-prompt) | (== seq) |

- **Reading the symptom:** the SEQUENTIAL outputs are ALSO garbage (`[s]\n[INSTALL]`,
  `[system/system/system`) — that is **expected**: TinyLlama-1.1B-Chat run on
  **raw, un-chat-templated** prompts behaves as a base model and produces
  repetitive gibberish. The sequential phase is the deterministic *reference*,
  not "correct text." The bug is that the CONCURRENT phase produces a *different*
  output — the `\nWHERE2.\nWHERE2.\nWHERE2.` loop signature, the classic
  "attention reads the same fixed/stale KV every step → model emits a fixed
  token → loops." 3 of 4 concurrent requests collapse to nearly the same
  degenerate token; prompt 3 (last in batch) matched.

## Outcome / decision

- **Root-cause A (the crash) is Closed by `05143b8`** and verified GPU here:
  paged batch>1 decode now RUNS (no reshape/out-of-slots/not-found, correct
  config). The dead-method bug (`with_max_batch(gpu_max_batch)` added to the
  deprecated `build_graph`, not the live `build_graph_for_metadata`) is fixed;
  see `PAGED_KV_EXECUTION_DISCONNECT.md`.
- **A NEW correctness bug is OPEN** — `PAGED_BATCH_DECODE_CONTAMINATION.md`:
  paged batch>1 decode is not correct (probe FAIL 3/4). NOT a crash, NOT a
  reshape/out-of-slots error, NOT cross-request block overlap. Symptom is a
  stale-cache decode loop (`\nWHERE2.`) at batch>1 only.
- **Exhaustive code inspection (this session) exonerates every isolated
  component**: scatter kernel `paged_kv_cache_scatter_fp32` batch indexing
  (b=idx/(seq_len*kv_hidden), per-request block_tables row, per-layer
  layer_base); paged read kernel `paged_attention_v2` batch indexing
  (batch_idx=blockIdx.x, seq_lens[batch_idx], q_offset); decode launch args
  (lib.rs:2511-2528); `execute_paged_attention_v2_native` validation
  (passes for batch>1 — no swallow to CPU bridge); forward() upload
  (session_model.rs:706-760, per-request block_tables + post-step-total
  seq_lens, distinct rows); `BlockAllocator::allocate` (pop_front → distinct
  blocks); `ChunkedPrefillScheduler` allocation (chunked_prefill.rs:365,
  total_len = prompt+max_tokens, so blocks ARE populated for full generation);
  PagedState sizing (`with_max_batch` threads gpu_max_batch); and the shape-morph
  path (`prepare_for_decode_batch` resizes only `[1,1,hidden]`/`[1,1]`/
  `[1,hidden]` activations — the rank-4 4D cache matches no arm → not resized
  → persists; block_tables/seq_lens classified as weights → excluded). Every
  piece is correct in isolation → this is an **integration bug only visible at
  runtime with real data**, beyond static inspection.
- Decision: defer the root-cause to the **gpuemu empirical oracle**
  (`gpuemu/diff_fuzz_paged.py`), the user's GPU-less kernel-correctness
  oracle, with a batch>1 multi-step scatter-then-read test case
  (single-call fuzzing may miss cross-step/integration bugs per
  `docs/gpuemu-rullur-recommendations.md` R1 — the harness may need
  extending for a batch>1 multi-request sequence). `RULLUR_PAGED_KV` stays
  env-gated OFF; `gpu_max_batch` default stays 1. **Do NOT flip either
  until the contamination is fixed and re-verified.**

## Next

1. Root-cause the contamination via gpuemu (isolate kernel-math vs integration
   at batch>1) — see `PAGED_BATCH_DECODE_CONTAMINATION.md`.
2. Apply fix → rebuild (`build_snapshot.py`) → re-run this verify cell.
3. On PASS: append DECISIONS D022, update the CLAUDE.md `RULLUR_PAGED_KV`
   bullet with the batch>1-decode-verified status, mark Task #25 done.
   Until then the paged path remains batch=1-verified (AMBIG_fpnoise, run
   20260623-2345) only.