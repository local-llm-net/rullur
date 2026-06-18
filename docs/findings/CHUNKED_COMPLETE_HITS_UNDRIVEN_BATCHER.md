# Finding: Chunked-path `complete_request` hits the never-driven ContinuousBatcher → one-shot "Request not found" ERROR per request

## Status

**Open (P3 — logging hygiene; no correctness impact).** Surfaced by run
`20260618-2345-tl-slotsfix-verify` (TinyLlama, `85e5d2e`/`3beec3f`, 4090) —
it was always present but **buried under the 682,541-line "out of slots" flood**
(filed in `KV_CACHE_OUT_OF_SLOTS_LOG_FLOOD.md`, Closed by `3beec3f`). Once
that flood was removed at the source, these 19 one-shot ERROR lines became
visible. Architecture-independent (the chunked path is the default for every
model). Not a regression from `3beec3f` — the cap only limits how many requests
the chunked scheduler packs, not the completion path.

## Symptom

`onstart.log` for the slotsfix verify cell ends with 19 lines (one per
`request_id` 1..19) of:

```
ERROR rullur_api::engine::step_loop: Step error: Backend error: Request RequestId(N) not found
```

emitted once each at request-completion time (22:53:29→52 over the bench),
**not** a flood (19 lines vs the old 682,541). The bench still passes:
synthetic 5/5 + sharegpt 6/6, 0 `requests_error`, real tokens produced. The
error is a teardown lookup miss, not a generation fault.

## Root cause

`ServingEngine::add_request_tokens` (`serving_engine/lifecycle.rs:101-106`)
enqueues each new request into **both** schedulers:

```rust
self.batcher.add_request(request.clone())?;                    // ContinuousBatcher.waiting
if let Some(ref scheduler) = self.chunked_scheduler {
    scheduler.add_request(request)?;                           // ChunkedPrefillScheduler.waiting_prefill
}
```

But `ServingEngine::step` dispatches to **only** the chunked scheduler when
`chunked_scheduler` is `Some` (`step.rs:42-48` → `step_chunked`), which is the
default (`construction.rs` sets `chunk_size: 512`). `ContinuousBatcher::schedule`
is **never called** on the chunked path, so requests added to
`ContinuousBatcher.waiting` are never promoted to `ContinuousBatcher.running`.

When a request completes, `step_chunked` calls
`self.complete_request_with_tokens(...)` (`step_chunked.rs:215, 431`), which
calls into `ContinuousBatcher::complete_request` (and friends —
`get_block_table`/`update_request`). Those look the request up in
`ContinuousBatcher.running` and return `Err(Backend("Request {:?} not found",
request_id))` (`scheduler.rs:248,271,289`; `block_manager.rs:152,189`) when it
isn't there. The `?` propagates the error up through `step_chunked` →
`engine.step()` → the step loop logs it at `tracing::error!`
(`step_loop.rs:135`).

The request is tracked correctly by the `ChunkedPrefillScheduler`
(`active_decode`/`active_prefill`) and by the `BlockAllocator`/`PagedKVCache`,
so generation and KV state are correct — only the redundant `ContinuousBatcher`
lookup misses.

## Effect

- **No correctness impact** — the request already completed (200 response,
  real output tokens); the error is the cleanup lookup failing on a batcher
  that was never the source of truth for this request.
- **Log hygiene / masking** — now that the out-of-slots flood is gone, these
  ERROR lines are the loudest thing in the log. 19 one-shot lines is benign,
  but they still read as "Step error" at ERROR and can mask a genuine
  completion-path fault in `grep`.
- **Mild perf** — one wasted `Err`-propagation per request at completion
  (negligible).

## What's expected to ship the fix

1. **Stop calling into the never-driven `ContinuousBatcher` on the chunked
   path.** `complete_request_with_tokens` (and any other
   `self.batcher.*` call sites reached from `step_chunked`) should route
   through the `ChunkedPrefillScheduler` (and `BlockAllocator`/`PagedKVCache`
   directly) when `chunked_scheduler` is `Some`, mirroring how `step`/`
   `has_pending` already branch on `chunked_scheduler.is_some()`.
2. **Or** make `ContinuousBatcher::complete_request` /
   `get_block_table` / `update_request` tolerant of a request that's only in
   `waiting` (return `Ok` / look in `waiting` too) — but (1) is cleaner: the
   batcher simply isn't on the chunked path.
3. Decide whether `add_request_tokens` should still double-enqueue into
   `ContinuousBatcher.waiting` when the chunked scheduler is active (it
   currently does, pointlessly on the chunked path). If not, guard the
   `self.batcher.add_request` call behind `chunked_scheduler.is_none()`.

Verify on a TinyLlama cell: `grep -c "not found" onstart.log` drops 19→0, bench
still synthetic 5/5 + sharegpt 6/6.

## Reproduction / verification

```
python3 scripts/run_cell.py --cell-id tinyllama-1.1b:rullur:4090 \
  --hf-name TinyLlama/TinyLlama-1.1B-Chat-v1.0 --tier 4090 --engines rullur \
  --max-dph 0.60 --hard-cap-usd 2.00 --run-id <run-id>
# onstart.log:
grep -c "RequestId.*not found" onstart.log   # 19 on 85e5d2e
rg -n "not found" crates/rullur-executor/src/paged_attention/scheduler.rs       # 248, 271, 289
rg -n "not found" crates/rullur-executor/src/paged_attention/block_manager.rs    # 152, 189
```

## Commits

* Surfaced against `85e5d2e` (run `20260618-2345-tl-slotsfix-verify`) —
  previously hidden under the `bfb0555` out-of-slots flood.
* Related: `KV_CACHE_OUT_OF_SLOTS_LOG_FLOOD.md` (Closed by `3beec3f` — the
  fix that removed the flood and exposed this), `PAGED_KV_EXECUTION_DISCONNECT.md`
  (the chunked-vs-continuous scheduler split is the same seam).