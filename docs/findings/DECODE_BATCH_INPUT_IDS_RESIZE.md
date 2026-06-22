# Finding: decode batch>1 input_ids buffer not resized before set_input (D011 step 3)

## Status

**Closed by `de4868c`** (verified GPU run `20260622-1851-tl-batch4-reverify`,
TinyLlama-1.1B, 4090, `gpu_max_batch=4`, binary `rullur-cuda-release-88e22c6`).
The `Host copy size mismatch` flood dropped 543,559 → 0; the
`verify_batched_decode.py` probe returned **PASS 4/4** (token-identical
sequential batch=1 vs concurrent batch=4); synthetic 5/5 + sharegpt 6/6, 0
errors. The paired batch=1 no-regression control
(`20260622-1851-tl-batch1-reverify`) is clean (0 floods, 5/5 + 6/6).

## Symptom

The first D011 step 3 verify cell (`20260622-1213-tl-batch4-verify`, TinyLlama,
4090, `gpu_max_batch=4`, binary `0eb90d7`) flooded
`Host copy size mismatch for BufferId(N): M != 4` — 543,559 lines / 118 MB
onstart.log — the moment the scheduler packed >1 decode request into a step.
The `verify_batched_decode.py` probe then crashed in its **sequential** phase
(`urllib.request.urlopen` raised against the error-flooded server). The cell
reported `SUCCESS rc=0` only because the probe step is wrapped in `|| true`
and the bench errors are non-fatal.

The mismatch sizes decode cleanly to the decode batch size:

| Mismatch                | count  | decode batch |
|-------------------------|-------:|-------------:|
| `8 != 4`  (BufferId 8740)  | 271,762 | 2 |
| `16 != 4` (BufferId 10260) | 161,419 | 4 |
| `12 != 4` (BufferId 9500)  | 109,287 | 3 |

Three input buffers (input_ids, position_ids, and a third `[1,1]` graph input)
stayed at the decode shape `[1, 1] = 4 bytes` while the host→device copy tried
to write `batch × 4` bytes. `out of slots` was 0 (the `3beec3f` cap holds —
this is a *different* flood, not a regression of that one).

## Root cause

The `set_input`-before-resize bug class that `d09e520` fixed for **prefill** was
still present for **decode batch>1**. In
`crates/rullur-api/src/engine/session_model.rs`:

- `forward` (capture-OFF hot path, the one `run_cell.py` defaults to via
  `RULLUR_DISABLE_CUDA_GRAPH=1`): `set_input(0, &input_bytes)` ran at the top
  (before the `if is_prefill / else` split), but `prepare_for_decode_batch(batch)`
  ran *inside* the `else` (decode) branch — i.e. **after** `set_input`. The
  prefill branch was already correct (`prepare_for_prefill` before `set_input`
  is the `d09e520` fix); only the decode branch reordered the resize to after
  the copy.
- `forward_decode` (capture-ON path): the same wrong order — `set_input` then
  `prepare_for_decode_batch`.

`prepare_for_decode_batch` (`crates/rullur-executor/src/session.rs:458`) *does*
resize `[1,1] → [batch,1]` for input_ids / positions (`session.rs:546-549`) and
correctly excludes weight tensors — the **resize logic was correct, only the
call order was wrong**. The host→device copy in `set_input` enforces size
equality, so a batch×4-byte copy into the 4-byte buffer fails immediately.

## Fix (`de4868c`)

Move `prepare_for_decode_batch` BEFORE `set_input` in both `forward` and
`forward_decode`, mirroring the `d09e520` prefill reorder:

- `forward`: the snapshot block now returns `(prefill_snapshot, decode_snapshot)`
  computed before `set_input` — prefill calls `prepare_for_prefill`, decode
  calls `prepare_for_decode_batch(input_ids.shape()[0])`. The late
  `prepare_for_decode_batch` call inside the decode branch is removed; the
  restore uses the early `decode_snapshot`.
- `forward_decode`: `prepare_for_decode_batch(batch_size)` now runs right after
  `begin_forward_pass` and before `set_input`; the late duplicate call is removed.

batch=1 is unchanged — `prepare_for_decode_batch(1)` is a no-op that returns the
current shapes (`session.rs:459-484`); `restore_decode_shapes` with that snapshot
is a no-op. The batch=1 baseline cell (`20260622-1213-tl-batch1-baseline`)
confirms 0 mismatch / 0 out-of-slots on the *pre-fix* `0eb90d7` binary, and the
fix is byte-identical to HEAD at batch=1 by construction.

## Verification

- **Local:** `cargo build --release -p rullur-api -p rullur-executor` clean;
  `cargo test --release -p rullur-executor prepare_for_decode_batch` —
  `test_prepare_for_decode_batch_and_restore` passes; `cargo clippy` clean (one
  pre-existing `unused batch_size` warning in `run_with_graph`, unrelated).
- **GPU (passed):** snapshot rebuild on `88e22c6` (includes `de4868c`) →
  `20260622-1851-tl-batch4-reverify` cell with `verify_batched_decode.py`.
  Result: 0 `Host copy size mismatch` + probe **PASS 4/4** (token-identical
  sequential vs concurrent) + synthetic 5/5 + sharegpt 6/6 + 0 `out of slots`.
  The probe's per-prompt text diff is also the proof that the *other* half of
  `9942210` (the per-request K/V slot + RoPE start_pos launch loops) is correct
  — unblocking the copy does not by itself prove the per-request dispatch.
  batch=4 also beat batch=1: synthetic TTFT 61.9 vs 85.7 ms (-28%), aggregate
  throughput 53.5 vs ~45 tok/s (+19%).

## Why this was latent until now

`gpu_max_batch` defaulted to 1 (D011 step 1+2, `681a95d`), so the batcher never
packed >1 decode request and the copy was always 4 bytes into 4 bytes. The bug
class is identical to the prefill one `d09e520` closed; the decode-batch half
was simply never exercised until step 3 flipped `gpu_max_batch > 1`. CLAUDE.md
already warns about the prefill version; this completes the warning to cover
decode batch>1.

## Refs

- `docs/findings/PAGED_KV_EXECUTION_DISCONNECT.md` — the MEDIUM increment this is
  part of; stays Open until this finding closes and the probe passes.
- `docs/findings/PHI3_INFERENCE_BROKEN.md` + CLAUDE.md — the `d09e520` prefill
  fix (same bug class, seq dimension). This is its batch-dimension analog.
- `docs/progress/runs/20260622-1213-tl-batch4-verify.md` — the failing cell.
- `docs/progress/runs/20260622-1213-tl-batch1-baseline.md` — the clean control.

## Commits

- `de4868c` — resize decode input buffers before set_input (fix; GPU verify
  pending).
- `9942210` — the per-request decode launch loop + `set_decode_batch_state`
  (the change that first exposed this by enabling `gpu_max_batch > 1`).

## Cost

- `20260622-1213-tl-batch4-verify`: $0.100 (the failing cell that surfaced this).
- `20260622-1213-tl-batch1-baseline`: $0.045 (clean control).
- Snapshot rebuild on `de4868c` + re-verify cell: pending (~$0.15).