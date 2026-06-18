---
run_id: 20260617-2313-tl-graphverify
date: 2026-06-17
engine: rullur
model: TinyLlama/TinyLlama-1.1B-Chat-v1.0
gpu: "RTX-4090 (sm_89), driver 550.120, CUDA 12.4"
cell_id: tinyllama-1.1b:rullur:4090
instance_id: 41385870
commands:
  - "scripts/run_cell.py --cell-id tinyllama-1.1b:rullur:4090 --hf-name TinyLlama/TinyLlama-1.1B-Chat-v1.0 --tier 4090 --engines rullur --enable-cuda-graph --max-dph 0.60 --hard-cap-usd 2.00 --run-id 20260617-2313-tl-graphverify"
status: fail
cost_usd: 0.061
commits: [63768cc, 331529e]
finding_refs: [KV_CACHE_AND_GRAPH_CAPTURE.md]
tags: [cuda-graph, sm_89, regression-verify, capture, buffer-resize]
---

# CUDA-graph capture on sm_89 — `63768cc` did NOT fix it

## What was run

First cell ever run against the `63768cc` graph-cache-invalidation fix.
Rented a 4090 (sm_89, instance 41385870), pulled snapshot `331529e`
(includes `63768cc` + `947eab1` + the sharded-safetensors dispatch), ran
`rullur serve` on TinyLlama-1.1B with `RULLUR_FORCE_CUDA_GRAPH=1` (capture
forced on), then the synthetic (5) + sharegpt (6) bench suites. Goal:
confirm `63768cc` closes the sm_89 capture break documented in
`KV_CACHE_AND_GRAPH_CAPTURE.md` so the `auto_on = sm_version() >= 89` gate
can stay.

Cost $0.061 (~10 min). Marker `SUCCESS rc=0` — but the payload treats
engine errors as non-fatal, so SUCCESS does NOT mean rullur worked (see
Results). This is exactly the marker-vs-reality gotcha: must pull the B2
artifacts to interpret.

## Results

Load succeeded (server log `logs/.../..._rullur.log`):
- `Loaded 201 weight tensors`; `KV cache initialized batch=1 dtype=BF16`
- `Built graph with 356 ops, 581 tensors`
- `CUDA graph capture enabled (sm_version=89, forced=true, auto_on=true)`
- startup `/health/ready` (`..._rullur_ready.json`):
  `model_loaded=true, backend=Cuda, fallback_count=0`

First request crashed the server — the SAME break as June 13's
`20260613-160600-tl-graphon`, now against `63768cc`:
- `Step error: ... Host copy size mismatch for BufferId(506): 44 != 4`
  (captured decode graph baked a 1-token `input_ids` buffer = 4 bytes; an
  11-token prefill = 44 bytes collides)
- `CUDA error at src/fused_kernels.cu:1369: operation failed due to a
  previous error during capture` (capture poisoned)
- First synthetic request: `TransferEncodingError: 400 Not enough data`
  (server died mid-response); all later requests: `Cannot connect to host
  localhost:8000` (server down)

Bench (`results/.../TinyLlama--TinyLlama-1.1B-Chat-v1.0_rullur.json`):

| Suite     | OK/Total | errors |
|-----------|---------:|-------|
| synthetic | 0/5      | 1 transfer-error + 4 connect-refused |
| sharegpt  | 0/6      | 6 connect-refused |

`_ready_post.json` and `gpu_sampler.log` are 0 bytes — server was dead
before the post-bench `/health/ready` and sampler could write.

## Outcome / decision

**`63768cc` (graph-cache invalidation on buffer resize) did not fix the
sm_89 capture break.** The root cause is not a stale cache entry — the
captured graph bakes a static 1-token `input_ids` buffer and cannot handle
variable-length prefill at all. Re-capture-per-prefill-length (static-shape
capture) is the real fix and is its own engineering project (out of v1
scope).

Actions (this iteration, DECISIONS D006):
1. Reverted the bare-default auto-on gate in
   `crates/rullur-api/src/engine/construction.rs`: `sm_version() >= 89` →
   `>= 999` sentinel, so a bare `rullur serve` never auto-enables capture.
   `run_cell.py` already forces `RULLUR_DISABLE_CUDA_GRAPH=1` by default,
   so grid cells were never affected; the sentinel protects the bare
   default (end-users / non-cell drivers).
2. `KV_CACHE_AND_GRAPH_CAPTURE.md` stays **Open** — updated with this
   reproduction. Capture ships off across the board until the
   static-shape fix lands.

## Next

- Run the phi3 load-verify cell **without** `--enable-cuda-graph` (capture
  off via `RULLUR_DISABLE_CUDA_GRAPH=1`) on snapshot `331529e` — the phi3
  load is independent of graph capture. (D007.)
- The captured-graph variable-input fix is deferred (rullur-cuda owner);
  track in `KV_CACHE_AND_GRAPH_CAPTURE.md`.