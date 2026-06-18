# KV cache batch=32 bug + CUDA graph capture vs sm_89

## Status

* **KV cache fix** (`f9eb9a5`) — landed and verified. SmolLM2 v6 cell
  proves rullur can now load 32-MHA-KV-head models on a 4090.
* **CUDA graph capture on sm_89** — still broken after `63768cc`.
  Run `20260617-2313-tl-graphverify` (4090, `RULLUR_FORCE_CUDA_GRAPH=1`,
  snapshot `331529e`) reproduced the exact failure: first request →
  `Host copy size mismatch for BufferId(506): 44 != 4` +
  `operation failed due to a previous error during capture`; synthetic
  0/5, sharegpt 0/6. The bare-default auto-on gate was reverted to a
  `>= 999` sentinel (DECISIONS D006) so capture ships OFF everywhere
  until a static-shape (re-capture-per-prefill-length) fix lands. **Open.**

## KV cache bug — what was wrong

`crates/rullur-api/src/engine/construction.rs:194` hardcoded
`batch=32` when initializing the GPU KV cache, immediately after
`model_loader.rs:457` had correctly allocated it at `batch=1`. The
second call silently clobbered the first with a 32x oversized cache.

KV cache size with batch=32 (fp32, max_seq_len=2048):

| Model              | layers | kv heads | head_dim | size on 4090 |
|--------------------|-------:|---------:|---------:|-------------:|
| TinyLlama 1.1B GQA | 22     | 4        | 64       | ~2.9 GB ✓ fit |
| SmolLM2 1.7B MHA   | 24     | **32**   | 64       | **~24 GB ✗ OOM** |

TinyLlama got lucky on the 4× GQA factor — even at batch=32 the cache
fit. SmolLM2 hits the wall at exactly the 4090's 24 GB VRAM ceiling.

Fix is a 3-line plumb: thread `max_batch_size` through `with_session`
/ `with_draft_session` and use it (clamped to 1 for v1 GPU KV cache)
instead of the hardcoded literal.

## SmolLM2 numbers after the fix (`20260613-160600-smollm-kv`)

| Suite     | Engine | OK/Total | TTFT p50 | Throughput p50 |
|-----------|--------|---------:|---------:|---------------:|
| synthetic | rullur | 5/5      | 61 ms    | 85 t/s         |
| synthetic | vllm   | 5/5      | 13 ms    | 203 t/s        |
| sharegpt  | rullur | 2/6      | 48 ms    | 85 t/s         |
| sharegpt  | vllm   | 6/6      | 15 ms    | 194 t/s        |

Two real llama-family rullur datapoints now exist in B2:
TinyLlama-1.1B (4 GQA KV heads) and SmolLM2-1.7B (32 MHA KV heads).
Throughput drops from 124 t/s on TinyLlama to 85 t/s on SmolLM2 —
the expected memory-bandwidth tax for 8x the KV cache traffic per
token.

## CUDA graph capture experiment — also doesn't work on sm_89

`scripts/run_cell.py --enable-cuda-graph` flag added in `95e292d`
flips `RULLUR_FORCE_CUDA_GRAPH=1` so we could A/B the gap-closing
hypothesis.

The TinyLlama cell `20260613-160600-tl-graphon` confirmed capture
is enabled (server log: `CUDA graph capture enabled (sm_version=89,
forced=true, auto_on=true)`) and proceeded to fail every single bench
request:

| Suite     | Engine | OK/Total |
|-----------|--------|---------:|
| synthetic | rullur | **0/5**  |
| sharegpt  | rullur | **0/6**  |

This is the same `Host copy size mismatch` / `cudaMemcpy failed`
class of bug documented in `docs/findings/SM86_FIRST_DECODE_FLAKY.md`,
which the original disable-graph-capture plan thought was an
sm_86-specific problem. It isn't — on sm_89 (RTX 4090, driver 580,
cuda 13.0) the captured decode graph also collides with
variable-length prefill `input_ids`. The plan's table predicting
capture would be on for sm_89 and off only for sm_86/sm_80 was
wrong.

Practical consequence: the 55ms → 12ms rullur-vs-vllm TTFT gap on
TinyLlama is *not* going to close by flipping the CUDA graph flag.
Closing it needs either:

* Fix the captured-graph buffer-resize bug (rullur-cuda owner)
* Or implement static-shape graph capture (re-capture per prefill
  length), which is its own engineering project.

Until then, ship with capture disabled across the board — now enforced:
the bare-default `auto_on` gate was reverted to a `>= 999` sentinel
(DECISIONS D006), so capture is off unless an operator sets
`RULLUR_FORCE_CUDA_GRAPH=1`.

## Re-verification against `63768cc` (2026-06-17) — still broken

`63768cc` ("invalidate CUDA graph cache on buffer resize") was the
attempted fix. Run `20260617-2313-tl-graphverify` (4090, sm_89,
`RULLUR_FORCE_CUDA_GRAPH=1`, snapshot `331529e` which includes `63768cc`)
reproduced the break on the very first request:

* Load OK: 201 weights, graph 356 ops, BF16 KV cache, capture enabled
  (`sm_version=89, forced=true, auto_on=true`), startup `/health/ready`
  `fallback_count=0`.
* First request: `Host copy size mismatch for BufferId(506): 44 != 4` +
  `CUDA error at src/fused_kernels.cu:1369: operation failed due to a
  previous error during capture`. synthetic 0/5, sharegpt 0/6; server
  dead before the post-bench probe.

Root cause is not a stale cache entry: the captured graph bakes a static
1-token `input_ids` buffer and cannot accept variable-length prefill.
The real fix is static-shape capture (re-capture per prefill length) —
out of v1 scope. See run `runs/20260617-2313-tl-graphverify.md` and
DECISIONS D006.

## Commits

* `f9eb9a5` rullur-api: respect max_batch_size when allocating GPU KV cache
* `95e292d` run_cell: --enable-cuda-graph flag for the A/B experiment
* `63768cc` rullur: invalidate CUDA graph cache on buffer resize (attempted fix; did NOT close the sm_89 break — re-verified 2026-06-17)
* `331529e` snapshot the re-verification cell ran against

## Cost

* SmolLM2 KV-fix cell:  $0.14
* TinyLlama graph A/B (2026-06-13):  $0.10
* TinyLlama graph re-verify (2026-06-17, `63768cc`): $0.061
* Builder rebuilds (×2): $0.012
* Total this slice:     ~$0.31
