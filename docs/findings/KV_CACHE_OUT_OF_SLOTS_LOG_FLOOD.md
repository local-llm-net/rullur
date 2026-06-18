# Finding: `CUDA KV cache out of slots` logged at ERROR on every step under batch=1 (197 MB log flood)

## Status

**Closed by `3beec3f` (verified GPU 2026-06-18, run
`20260618-2345-tl-slotsfix-verify`).** Filed from run
`20260618-2100-phi3-vocabfix-verify` (Phi-3, `bfb0555`, 4090). The first
framing — "logging hygiene + possible perf" — was **wrong**: this was never
just noisy logging, it was a real **scheduler over-scheduling bug**.
`ChunkedPrefillScheduler` (the hot path when `chunk_size > 0`, which is the
default — `construction.rs` sets `chunk_size: 512`) had **no request-count
cap**, only the `max_batch_tokens` token budget. So under the default
`gpu_max_batch = 1` (one KV slot) it packed every active decode request into
one batch, and `SessionBackedModel::forward`/`forward_decode`'s
`reset_request_state(rid)?` loop over-scheduled the 1-slot cache — the first
request claimed the slot, every other request errored every step. The `min(
max_batch_size, gpu_max_batch)` clamp the CLAUDE.md note describes reaches
`ContinuousBatcher` (`construction.rs:319` → `mod.rs:388`) but **NOT**
`ChunkedPrefillScheduler`. **Fix (`3beec3f`):** thread `max_batch_size` into
`ChunkConfig` + `ChunkedPrefillScheduler` and `break` `schedule()` when
`batch.len() >= max_batch_size`. With the default `gpu_max_batch = 1` the
batch now holds one request, matching the 1-slot cache, so the "out of
slots" error cannot fire — the flood dies at the source (not throttled or
downgraded). Orthogonal to the Phi-3 vocab fix (`PHI3_INFERENCE_BROKEN.md`
#4, Closed by `bfb0555`) — KV-slot scheduling, unchanged by `bfb0555`, and
pre-existing.

**Verified GPU:** `grep -c "out of slots" onstart.log` = **0** (was 682,541);
onstart.log = **45 KB / 492 lines** (was 197 MB / 682,541 lines, ~1400×
smaller); synthetic **5/5, 0 errors** (13952 input + 567 output tokens, TTFT
85 ms, TPOT 7.8 ms); sharegpt **6/6, 0 errors** — the cap also cleared the
sharegpt empty-string issue (the over-scheduling had been starving a
request's decode, producing empty output). A new P3 finding
(`CHUNKED_COMPLETE_HITS_UNDRIVEN_BATCHER.md`) was surfaced by the same run:
19 one-shot `RequestId(N) not found` ERROR lines (pre-existing teardown
noise, previously buried under the flood).

## Symptom

The `onstart.log` for the Phi-3 verify cell is **197 MB** — **682,541** lines of:

```
ERROR rullur_api::engine::step_loop: Step error: Backend error: CUDA KV cache out of slots: request_id=9 (max_slots=1). All slots are occupied by other active requests; continuous batching requires releasing completed requests.
```

at **~48,000 lines/sec** over the 14 s synthetic bench. Breakdown by request:
`request_id=9` → 283,883; `10` → 282,972; `12` → 114,296; `11` → 1,383 (plus 6
one-shot `RequestId(N) not found`). The bench JSON still reports synthetic
`requests_ok: 5, requests_error: 0` with 599 real output tokens — so the flood
is **non-fatal**: the waiting requests eventually get the freed slot and
complete. The ERROR-level flood is the problem, not the behavior.

## Root cause

**The scheduler over-schedules; the reset loop and ERROR log are downstream
symptoms, not the bug.**

The active scheduler under the default config (`chunk_size: 512`,
`construction.rs:333`) is **`ChunkedPrefillScheduler`**, not
`ContinuousBatcher` (`step.rs:42-48` dispatches to `step_chunked` when
`chunked_scheduler` is `Some`). `ChunkedPrefillScheduler::schedule`
(`chunked_prefill.rs:241`) packs every active decode request into the batch —
its only gate is the `max_batch_tokens` (4096) token budget
(`chunked_prefill.rs:247`), and each decode request costs just 1 token, so up
to 4096 decode requests pack into one batch. There is **no request-count
clamp** — the `min(max_batch_size, gpu_max_batch)` value is threaded into
`ContinuousBatcher` (`mod.rs:388`) but never into `ChunkedPrefillScheduler`
(`mod.rs:402` constructed `ChunkConfig` with no `max_batch_size`).

`step_chunked` (`step_chunked.rs:250-264`) then builds an N-entry
`request_ids` list from that batch and hands it to
`SessionBackedModel::forward`/`forward_decode`, which loops
`backend.reset_request_state(rid.0)?` over **all** of them
(`session_model.rs:617-622` prefill, `:762-767` decode). The `?` short-circuits
on the first request that cannot get a slot. `CudaBackend::reset_request_state`
(`rullur-cuda/src/lib.rs:3666-3695`) has exactly one KV slot (allocated from
`kv_batch = min(max_batch_size, gpu_max_batch) = 1`, `model_loader.rs:580` /
`construction.rs:226`): the first request claims it, the second hits the `else`
at `lib.rs:3672-3685` and returns `Err(Backend("CUDA KV cache out of slots:
request_id={} (max_slots={})…"))`. `forward` returns `Err`, `step_chunked`
returns `Err` (`?` at `step_chunked.rs:299`), and the step loop logs it at
`tracing::error!("Step error: {}", e)` (`step_loop.rs:135`) and retries next
step. The failing requests are never removed from `active_decode` (only
`complete_request` removes them), so `has_pending()`
(`lifecycle.rs:227-233`) stays true and the loop re-arms every step — hence
the ~48 K/s flood. Non-fatal: the slot-holder eventually decodes to
completion (or the random `HashMap` iteration order lands the slot-holder
first on some steps), the freed slot lets the next request through, and all
requests complete (synthetic 5/5, 599 tokens) — just buried under 682 K ERROR
lines.

## Effect

- **No correctness impact** — generation is correct (synthetic 5/5, real
  tokens). The rejection is backpressure, not a fault.
- **I/O + log hygiene** — 197 MB per cell, ~1000× a healthy log. B2 upload of
  `onstart.log` every 30 s ships this; the cell pulled a 197 MB file back for
  analysis.
- **Real-error masking** — 682 K ERROR lines make a genuine error invisible in
  `grep`. (The vocab reshape fix was found *despite* this, only because the
  reshape error has a distinct string.)
- **Possible perf drag** — the 48 K/s step-loop spin while waiting burns CPU and
  may add latency jitter to the active request (unmeasured). The user's parity
  goal (throughput/TTFT vs vLLM) makes this worth fixing.

## What was shipped

1. **Cap `ChunkedPrefillScheduler` to `gpu_max_batch` (the fix — `3beec3f`).**
   Added `max_batch_size: usize` to `ChunkConfig` (default `usize::MAX`,
   preserving the old unbounded behavior for tests/legacy callers) and
   `break` `schedule()` when `batch.len() >= max_batch_size` in all three
   packing loops (decode, continuing-prefill, waiting-prefill). The
   `ChunkConfig` at `serving_engine/mod.rs` construction is now set from
   `ServingConfig.max_batch_size`, which is already `min(max_batch_size,
   gpu_max_batch)` (`construction.rs:319`). Under the default `gpu_max_batch=1`
   the batch now holds one request, matching the 1-slot cache, and the "out of
   slots" error cannot fire — the flood is removed at the source, not
   throttled or downgraded. Regression test
   `test_schedule_caps_batch_to_max_batch_size` proves a capped scheduler
   (`max_batch_size=1`) holds one request while three are decode-active, and
   an uncapped scheduler (`usize::MAX`) packs all three.
2. **"Verify the batcher gate" (original item #3) — ANSWERED.** The gate did
   **not** reach the chunked path — that was the bug. `ContinuousBatcher` was
   correctly clamped; `ChunkedPrefillScheduler` was not. The fix threads the
   same clamp through both paths.
3. **Downgrade-to-DEBUG / step-loop backoff (original items #1, #2) — not
   done, deliberately.** With the cap the error cannot fire under `batch=1`, so
   leaving it at ERROR is correct (it becomes a genuine invariant-violation
   alarm rather than expected backpressure). If `gpu_max_batch` is later raised
   >1 before D011 step 3 (per-batch `seq_lens` + `batch_idx` threading) lands,
   the error may reappear as real backpressure — at that point downgrade +
   backoff should be implemented as part of step 3, not as a band-aid here.
4. **Confirm on a LLaMA `onstart.log`** that the flood pre-existed `bfb0555`
   (architecture-independent) and that `3beec3f` shrinks it on both — pending
   the GPU verify cell.

## Reproduction / verification

```
python3 scripts/run_cell.py --cell-id phi-3-mini:rullur:4090 \
  --hf-name microsoft/Phi-3-mini-4k-instruct --tier 4090 --engines rullur \
  --max-dph 0.60 --hard-cap-usd 2.00 --run-id <run-id>
# onstart.log (B2 cells/<run-id>/<cell_id>/onstart.log):
grep -c "out of slots" onstart.log   # 682541 on bfb0555
```

No GPU needed to confirm the code path:
```
# Scheduler (the root cause — now capped by 3beec3f):
rg -n "max_batch_size" crates/rullur-executor/src/paged_attention/chunked_prefill.rs   # ChunkConfig field + schedule() guards
rg -n "max_batch_size" crates/rullur-executor/src/serving_engine/mod.rs                # threaded into ChunkConfig
# Symptom path (unchanged — now unreachable under batch=1):
rg -n "out of slots" crates/rullur-cuda/src/lib.rs          # 3680-3684
rg -n "Step error|tracing::error" crates/rullur-api/src/engine/step_loop.rs   # 135
rg -n "reset_request_state" crates/rullur-api/src/engine/session_model.rs    # 617-622, 762-767
# Regression test:
cargo test --package rullur-executor --lib chunked::tests::test_schedule_caps_batch_to_max_batch_size
```

## Commits

* Discovered against HEAD `bfb0555` (run `20260618-2100-phi3-vocabfix-verify`).
* **Fixed by `3beec3f`** — cap `ChunkedPrefillScheduler` to `gpu_max_batch`.
  Code: `crates/rullur-executor/src/paged_attention/chunked_prefill.rs`
  (`ChunkConfig.max_batch_size`, `ChunkedBatch::len`, `schedule()` guards),
  `crates/rullur-executor/src/serving_engine/mod.rs` (thread `config.max_batch_size`
  into `ChunkConfig`). Local: `cargo build` + `cargo test` + `cargo clippy` clean;
  regression test green.
* **Verified GPU** by run `20260618-2345-tl-slotsfix-verify` (TinyLlama,
  `85e5d2e`/`3beec3f`, 4090): `grep -c "out of slots"` 682,541→0; onstart.log
  197 MB/682K lines→45 KB/492 lines; synthetic 5/5 + sharegpt 6/6, 0 errors.
* Related: `PHI3_INFERENCE_BROKEN.md` (#4 Closed by `bfb0555`; orthogonal),
  `PAGED_KV_EXECUTION_DISCONNECT.md` (D011 batch=1 + step 3 pending — the cap
  here is the scheduler-side half of "don't schedule >1 request into a 1-slot
  cache"; the kernel-side half, per-batch `seq_lens`, remains step 3),
  `CHUNKED_COMPLETE_HITS_UNDRIVEN_BATCHER.md` (P3, surfaced by the same
  verify run — pre-existing teardown noise the flood had buried).