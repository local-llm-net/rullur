# Finding: `CUDA KV cache out of slots` logged at ERROR on every step under batch=1 (197 MB log flood)

## Status

**Open (P2 — logging hygiene + possible perf; no correctness impact).** Filed
from run `20260618-2100-phi3-vocabfix-verify` (Phi-3, `bfb0555`, 4090). Orthogonal
to the Phi-3 vocab fix (#4 in `PHI3_INFERENCE_BROKEN.md`, which is Closed) — this
is KV-slot backpressure logging, unchanged by `bfb0555`, and pre-existing. It
only became visible once Phi-3 actually served (pre-fix it died at the reshape
before any decode could flood). Almost certainly present on LLaMA verify runs
too (same batch=1 + concurrent-bench pattern; the KV-slot logic is in
`rullur-cuda`, architecture-independent) — not yet confirmed against a LLaMA
`onstart.log`.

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

`SessionBackedModel::forward` calls `backend.reset_request_state(rid)` for
**every** request in the batch at the start of each step
(`session_model.rs:617-622`). `CudaBackend::reset_request_state`
(`rullur-cuda/src/lib.rs:3666-3685`) returns `Err(Backend("CUDA KV cache out of
slots: request_id={} (max_slots={}). All slots are occupied…"))` when the KV
cache has no free slot. With the default `gpu_max_batch = 1` (one KV slot), the
bench client fires its requests concurrently; only one request gets the slot,
the rest are rejected. The step loop (`step_loop.rs:135`) logs every rejection
at `tracing::error!("Step error: {}", e)` and **retries the pending request on
the next step** — so each waiting request re-emits the rejection every step
until the active request finishes and frees its slot. The ~48 K/s rate says the
step loop is **busy-spinning** while requests wait (no backoff/sleep), which
burns a CPU core and risks starving the active request.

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

## What's expected to ship the fix

1. **Downgrade the "out of slots" rejection to DEBUG/TRACE** (or rate-limit per
   request_id). It is expected backpressure under batch=1, not an error. Cheapest
   fix; removes the flood and the masking risk. In `reset_request_state`
   (`lib.rs:3666-3685`) return a distinct non-error `Backpressured` signal, and
   have the step loop log it at DEBUG (or skip) instead of `tracing::error!`
   (`step_loop.rs:135`).
2. **Add backoff to the step-loop retry** so a waiting request does not
   busy-spin at 48 K/s — e.g. a short `sleep`/`yield` when no slot was acquired,
   or wait on a "slot freed" signal. This is the perf half.
3. **Verify the batcher gate** (`gpu_max_batch` clamp, D011 step 1+2) actually
   prevents scheduling >1 request into a 1-slot cache. The flood shows
   request_ids 9–12 all reaching `reset_request_state` — confirm whether the
   batcher is over-scheduling or whether the step loop alone drives the retry
   (the latter is fine, just needs (1)+(2)).
4. Confirm on a LLaMA `onstart.log` that the flood pre-exists `bfb0555`
   (architecture-independent), so the fix is credited to a separate commit, not
   the vocab fix.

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
rg -n "out of slots" crates/rullur-cuda/src/lib.rs          # 3680-3684
rg -n "Step error|tracing::error" crates/rullur-api/src/engine/step_loop.rs   # 135
rg -n "reset_request_state" crates/rullur-api/src/engine/session_model.rs    # 617-622
```

## Commits

* Discovered against HEAD `bfb0555` (run `20260618-2100-phi3-vocabfix-verify`).
* Related: `PHI3_INFERENCE_BROKEN.md` (#4 Closed by `bfb0555`; orthogonal),
  `PAGED_KV_EXECUTION_DISCONNECT.md` (D011 batch=1 + step 3 pending).