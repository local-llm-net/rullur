# Finding: Chunked-path `complete_request` hits the never-driven ContinuousBatcher → one-shot "Request not found" ERROR per request

## Status

**Closed by `3d611b5`** (verified GPU run `20260623-0330-tl-p3-teardown-verify`,
TinyLlama, 4090, binary `rullur-cuda-release-3d611b5`):
`grep -cE "RequestId|Step error: Backend error: Request" onstart.log` **0**
(was 5-19 on prior cells), 0 `ERROR rullur` lines, synthetic 5/5 + sharegpt 6/6
(`requests_ok` 5/5 and 6/6, `requests_error` 0 in both), 0 `out of slots`, 0
reshape. The fix guards the three unconditional `self.batcher.*` call sites in
`rullur-executor/src/serving_engine/lifecycle.rs` (`add_request`,
`abort_request`, `complete_request_with_tokens`) behind
`chunked_scheduler.is_none()`, so the never-driven `ContinuousBatcher` is no
longer touched on the chunked path. Side-benefit: the old `?` early-return on
`batcher.abort`/`batcher.complete` (which errored on the chunked path) had
skipped `generated_tokens`/`request_states` cleanup — that small leak is also
gone. Cost: snapshot build $0.007 + verify cell $0.034 = $0.041.

Previously **Open (P3 — logging hygiene; no correctness impact).** Surfaced by
run `20260618-2345-tl-slotsfix-verify` (TinyLlama, `85e5d2e`/`3beec3f`, 4090) —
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

`ServingEngine::add_request_tokens`
(`rullur-executor/src/serving_engine/lifecycle.rs:101-106`, pre-fix)
enqueued each new request into **both** schedulers:

```rust
self.batcher.add_request(request.clone())?;                    // ContinuousBatcher.waiting
if let Some(ref scheduler) = self.chunked_scheduler {
    scheduler.add_request(request)?;                           // ChunkedPrefillScheduler.waiting_prefill
}
```

But `ServingEngine::step` dispatches to **only** the chunked scheduler when
`chunked_scheduler` is `Some` (`rullur-executor/src/serving_engine/step.rs:42-46`
→ `step_chunked`), which is the default (`construction.rs` sets `chunk_size:
512`). `ContinuousBatcher::schedule` is **never called** on the chunked path,
so requests added to `ContinuousBatcher.waiting` are never promoted to
`ContinuousBatcher.running`.

When a request completes, `step_chunked` calls
`self.complete_request_with_tokens(...)`
(`rullur-executor/src/serving_engine/step_chunked.rs:215,431`), which (pre-fix)
unconditionally called into `ContinuousBatcher::complete_request` (and friends
— `get_block_table`/`update_request`). Those look the request up in
`ContinuousBatcher.running` and return `Err(Backend("Request {:?} not found",
request_id))` (`rullur-executor/src/paged_attention/scheduler.rs:248,271,289`;
`rullur-executor/src/paged_attention/block_manager.rs:152,189`) when it isn't
there. The `?` propagated the error up through `step_chunked` → `engine.step()`
→ the API step loop logged it at `tracing::error!`
(`rullur-api/src/engine/step_loop.rs:135`).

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

## Fix shipped (`3d611b5`)

Applied options (1) + (3) from the original "expected fix" list — guard all
three unconditional `self.batcher.*` call sites in
`rullur-executor/src/serving_engine/lifecycle.rs` behind
`chunked_scheduler.is_none()`, mirroring the branching already used by
`has_pending`/`num_waiting`/`num_running`/`get_generated_tokens` in the same
file:

- `add_request_tokens`: `if let Some(scheduler) = self.chunked_scheduler {
  scheduler.add_request(request)? } else { self.batcher.add_request(request)?
  }` (the old `request.clone()` is dropped — only one scheduler receives it).
- `cancel_request`: `else { self.batcher.abort_request(request_id)? }`.
- `complete_request_with_tokens`: `else { self.batcher.complete_request(request_id)? }`.

`step()` dispatches chunked XOR continuous (`step.rs:42-46`), so exactly one
scheduler is ever live; the `else` branch only fires on the continuous path
(where `chunked_scheduler` is `None`). Side-benefit: the old `?` early-return
on `batcher.abort`/`batcher.complete` (which errored on the chunked path) had
skipped `generated_tokens`/`request_states` cleanup — that small leak is gone
too. Local: `cargo check` + `clippy` + 181 `cargo test -p rullur-executor` pass.

## Reproduction / verification

Verified GPU run `20260623-0330-tl-p3-teardown-verify` (TinyLlama, 4090,
binary `rullur-cuda-release-3d611b5`, snapshot built from `3d611b5`):

```
grep -cE "RequestId|Step error: Backend error: Request" onstart.log   # 0  (was 5-19 pre-fix)
grep -cE "ERROR rullur" onstart.log                                    # 0
# bench JSON: synthetic requests_ok=5/5 requests_error=0; sharegpt requests_ok=6/6 requests_error=0
```

Reproduction command (pre-fix produced 5-19 lines; post-fix produces 0):

```
python3 scripts/run_cell.py --cell-id tinyllama-1.1b:rullur:4090 \
  --hf-name TinyLlama/TinyLlama-1.1B-Chat-v1.0 --tier 4090 --engines rullur \
  --max-dph 0.60 --hard-cap-usd 2.00 --run-id <run-id>
rg -n "not found" crates/rullur-executor/src/paged_attention/scheduler.rs       # 248, 271, 289
rg -n "not found" crates/rullur-executor/src/paged_attention/block_manager.rs    # 152, 189
```

## Commits

* Surfaced against `85e5d2e` (run `20260618-2345-tl-slotsfix-verify`) —
  previously hidden under the `bfb0555` out-of-slots flood.
* **Fixed by `3d611b5`** (verified GPU run `20260623-0330-tl-p3-teardown-verify`,
  TinyLlama, 4090, binary `rullur-cuda-release-3d611b5`): guards the three
  unconditional `self.batcher.*` call sites in
  `rullur-executor/src/serving_engine/lifecycle.rs` behind
  `chunked_scheduler.is_none()`. `RequestId ... not found` 5-19→0, 0
  `ERROR rullur`, synthetic 5/5 + sharegpt 6/6.
* Related: `KV_CACHE_OUT_OF_SLOTS_LOG_FLOOD.md` (Closed by `3beec3f` — the
  fix that removed the flood and exposed this), `PAGED_KV_EXECUTION_DISCONNECT.md`
  (the chunked-vs-continuous scheduler split is the same seam).