# Finding: batch>1 decode per-step buffer realloc (cudaMalloc+zero+cudaFree) was the throughput killer

## Status

**Closed by `eb7e2ab`** (verified GPU run `20260625-1245-tl-bufpool-perf`,
TinyLlama-1.1B, 4090: batch=2 `host_us` 5025→225 us (22× drop), `prepare_us`
~5000→201 us (~25× drop), batch>1 now scales sub-linearly (1.76× per-token at
batch=2), sharegpt +61% aggregate throughput, probe PASS 4/4 byte-identical,
0 regressions). The fix is env-gated `RULLUR_BUFFER_POOL=1`, default OFF.

## The bug

At `gpu_max_batch > 1`, `prepare_for_decode_batch`
(`crates/rullur-executor/src/session.rs:482`) grow/shrink-resizes every
activation tensor's batch axis **every decode step**:

- `batch<=1`: early-returns (no resize) → 57 us `host_us`.
- `batch>1`: for each activation tensor, `resize_buffer` (`executor.rs:74`)
  → `allocate_buffer` (`rullur-cuda/src/lib.rs:4070`: `CudaBuffer::new` =
  **cudaMalloc** + `vec![0u8; size]` + `copy_from_host(&zeros)` = a **zeroing
  H2D copy that synchronizes**) + `free_buffer` (`:4089`: drop → **cudaFree**)
  + `clear_graph_cache`. Then `restore_decode_shapes` (`session.rs:617`)
  resizes them all back to `[1,1,hidden]` after the forward — doubling it.

~12-20 resizes/step × ~250 us each (cudaMalloc + zeroing-copy + cudaFree, each
syncs) = **~5 ms/step of pure host-path sync** at batch>1. This is the only
host branch that differs batch=1 vs batch>1.

## The mechanism (why batch>1 gave zero throughput gain)

Measured by the D026 profiling cell (`20260625-1216-tl-profdecode`, `bb7d13b`):
per-decode-forward wall scaled **linearly** with batch (batch=1 ≈5.5 ms,
batch=2 ≈11.0 ms) → per-token cost constant across batch → **zero throughput
gain from batching**. The graph-execute path (launch+kernel) parallelized
sub-linearly (5416→5976 us, +0.56 ms for 2× batch — the paged kernel already
handled batch>1); the host path exploded linearly (57 us→5025 us) and was the
killer. See `PAGED_DECODE_KERNEL_IS_BATCHED.md` (D025/D026) for the full
re-framing that pinned this.

## The fix (`eb7e2ab`) — free-list pool, NOT high-water-mark

A device-buffer free-list pool in `CudaBackend`
(`rullur-cuda/src/lib.rs`):

- `allocate_buffer`: if the pool has a freed same-size buffer, reuse it (no
  cudaMalloc, no zeroing); else fresh cudaMalloc + zero (current path, also the
  one-time init for persistent buffers).
- `free_buffer`: return the buffer to the pool (no cudaFree) instead of
  dropping it.

Steady-state decode resize becomes O(1) hash ops — the per-step
cudaMalloc/zero/cudaFree is gone. The grow/shrink graph-metadata mutation
stays (cheap); only the device alloc/free is eliminated.

**Why the pool variant over the high-water-mark variant D026's plan named:**
the high-water-mark fix (allocate once at `[max_batch,..]`, skip the resize
loop) touches the shape-morph state machine shared between prefill (seq-axis
restore) and decode-batch (batch-axis restore) — `restore_decode_shapes` is
shared, and keeping a high-water batch axis collides with `prepare_for_prefill`'s
`[1,1,h]`-only match arms + the shape-heuristic weight classification
(`[batch,hidden]` looks like a weight). The pool achieves the same goal
(eliminate the per-step device alloc/free) **without any shape-morph change** —
surgical, lower-risk, correct-by-construction. The residual ~200 us `prepare_us`
(the unavoidable graph-metadata + lock overhead) is the high-water-mark's
remaining prize — a small follow-on, now low priority.

## Correctness

Pool reuse **skips the zeroing** — safe because the resized buffers are
**transient activations** (Q/K/V/hidden/input_ids/positions/output) always
fully overwritten before read. Persistent buffers (the 4D paged KV cache
`k_cache_4d`/`v_cache_4d`) are 4D-shaped → never match a resize arm → allocated
once at init via `allocate_buffers` (pool miss → zeroed) and never resized.
`copy_host_into_buffer` (`lib.rs:3515`) asserts `data.len() ==
record.shape.size_bytes()`; the pool is keyed by `size_bytes` so the
`buffer.len == shape.size_bytes` invariant holds on reuse. Verified
byte-identical: probe PASS 4/4 (`n_mismatches=0`), 0 regressions.

## Verification (GPU run `20260625-1245-tl-bufpool-perf`, `eb7e2ab`)

| metric (p50) | D026 pool-OFF | pool ON | Δ |
|---|---|---|---|
| batch=2 `host_us` | 5025 us | 225 us | 22× drop |
| batch=2 `prepare_us` | ~5000 us* | 201 us | ~25× drop |
| batch=2 total/forward | 11021 us | 6324 us | 1.74× faster |
| batch=2 per-token | ~5511 us | 3162 us | 1.76× vs batch=1 |
| sharegpt total tput | 86.4 t/s | 139.0 t/s | +61% |
| synthetic total tput | 131.2 t/s | 132.5 t/s | parity (b=1-dominated) |
| probe | 4/4 | 4/4 (n_mismatch=0) | byte-identical |
| regressions | — | 0 all | clean |

(*D026 had coarse `host_us` only; `prepare_us` is the only batch-differing host
branch, so the batch=2 host_us ≈ prepare_us there. The e85489a finer-grained
build aborted on bad-egress hosts, so the fine split was first measured here
with the pool ON — `prepare_us`=201 us confirms the resize loop is now cheap.)

`launch_us` now dominates (>95% at both batch sizes) — the next decode-TPOT
keystone is the ~400-launches/step at capture-OFF (CUDA-graph capture, broken
on sm_89; nsys to split launch/kernel first).

## Refs

- `docs/progress/runs/20260625-1245-tl-bufpool-perf.md` (this fix's verify cell).
- `docs/progress/runs/20260625-1216-tl-profdecode.md` (D026 — pinned the
  host-path culprit; the baseline this fix is measured against).
- `docs/findings/PAGED_DECODE_KERNEL_IS_BATCHED.md` (D025/D026 re-framing —
  the bottleneck analysis this fix closes; its "Verification plan" step 3
  named the high-water-mark variant; the pool variant was chosen instead, see
  above).
- `docs/progress/DECISIONS.md` D026 (profiling), D027 (this fix).
- `crates/rullur-cuda/src/lib.rs:4070` (`allocate_buffer` + pool),
  `:4122` (`free_buffer` + pool), `buffer_pool_enabled()` (env gate).
- `crates/rullur-executor/src/session.rs:482` (`prepare_for_decode_batch` —
  the resize loop), `:617` (`restore_decode_shapes`).
- `crates/rullur-executor/src/executor.rs:74` (`resize_buffer` =
  allocate+free+clear_graph_cache).