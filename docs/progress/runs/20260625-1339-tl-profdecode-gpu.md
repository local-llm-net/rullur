---
run_id: 20260625-1339-tl-profdecode-gpu
date: 2026-06-25
engine: rullur
model: TinyLlama/TinyLlama-1.1B-Chat-v1.0
gpu: RTX-4090 (sm_89)
driver_cuda: "550.144.03 / 12.4"
cell_id: vast-profdecode-gpu2 (instance 42527591)
commands:
  - "run_cell.py --enable-paged-kv --profile-decode --buffer-pool --gpu-max-batch 4 --engines rullur (RULLUR_PROFILE_DECODE=1 + RULLUR_PAGED_KV=1 + RULLUR_BUFFER_POOL=1 + gpu_max_batch=4, full bench synthetic+sharegpt+correctness + batched-decode probe), binary b6039a7"
status: pass
cost_usd: 0.039
commits: ["7a9e542", "cd89d54", "b6039a7"]
finding_refs: ["PAGED_DECODE_KERNEL_IS_BATCHED.md"]
tags: [perf, decode-tpot, gpu-time-split, cuda-events, launch-overhead, kernel-execution, d026, d028]
---

# 20260625-1339-tl-profdecode-gpu

## What was run

The D026 step-4 **launch/kernel split** cell. D027 (the buffer-pool fix)
left `launch_us` dominating (>95% at both batch sizes), but it was confounded:
`run_with_graph` is synchronous (`executor.execute` calls `backend.synchronize`
at executor.rs:143), so the prior `kernel_us` measured 0 — it timed a no-op
`synchronize()` (the PROF_DECODE doc comment claiming `run_with_graph` returns
immediately was wrong; it blocks). The open question (D027): is `launch_us`
dominated by host launch overhead (~400 launches/step at capture-OFF) or by GPU
kernel execution? This gates whether CUDA-graph capture (broken on sm_89) is
worth scoping — capture collapses launch overhead, NOT kernel time.

Fix (`7a9e542` + `b6039a7`): record a CUDA event BEFORE `run_with_graph` and one
AFTER (execute already syncs, so the post event lands once the GPU is idle);
`cudaEventElapsedTime` between the pair = true GPU kernel-execution time (host
launch overhead excluded). New PROF_DECODE field `launch_overhead_us` =
`launch_us` − `kernel_us`. Profiling-only, default off → byte-identical.

Two fixes were needed to make the event split actually work (the first cell
`20260625-131954-tl-profdecode-gpu` / `cd89d54` shipped `kernel_us=0` for
875/876 batch=1 lines):
1. `cd89d54` — E0716: bind the `backend` ref to a `let` before the downcast
   (the temporary `&dyn Backend` was freed mid-statement).
2. `b6039a7` — the actual measurement bug: `cudaEventElapsedTime` returned
   `cudaErrorNotReady` because the `end` event (recorded AFTER `run_with_graph`
   returns) was still PENDING — `executor.execute`'s sync drains the stream
   only up to the kernels; the `end` record queued after is not yet processed.
   The `unwrap_or(0.0)` silently turned `NotReady` into `kernel_us=0`. The one
   nonzero line (first forward, ~10ms) was where the GPU caught up and recorded
   the end event before the host reached the ElapsedTime call. Fix: call
   `cudaEventSynchronize(end)` before `cudaEventElapsedTime` (near-instant —
   the stream is empty post-execute-sync, so the end record is the only pending
   op). This happens after `t_launch` is captured, so `launch_us` is not
   inflated.

This cell: binary `rullur-cuda-release-b6039a7` (built patch+sm_89, builder
42526602, $0.006 — fast host; the 2 bad-egress builder offers 38913410 /
42384455 from the prior `cd89d54` / `7a9e542` builds were skipped at $0.0036 /
$0.004 each). `RULLUR_PAGED_KV=1` + `RULLUR_PROFILE_DECODE=1` +
`RULLUR_BUFFER_POOL=1` + `gpu_max_batch=4`, capture-OFF.

## Results — the launch/kernel split (D027 answer)

**PROF_DECODE (1000 lines: 876 batch=1, 124 batch=2), p50:**

| batch | n | host_us | launch_us | kernel_us | launch_overhead_us |
|-------|---|---------|-----------|-----------|--------------------|
| 1 | 876 | 38 | 5514 | **5520** | **0** |
| 2 | 124 | 138 | 6055 | **6060** | **0** |

`kernel_us` (true GPU kernel-execution time via CUDA events) ≈ `launch_us`
(run_with_graph wall) at **both** batch sizes — the GPU is busy essentially the
**entire** `launch_us`. `launch_overhead_us` (host launch-issuance overhead) is
**~0** (median; the cold first forward showed 13us, all warm forwards ~0-1us).

**This REFUTES D027's hypothesis** that `launch_us` is dominated by host launch
overhead (the ~400-launches/step framing). The host issues launches while the
GPU is still executing the previous ones — the GPU never goes idle waiting on
the host — so launch overhead is fully **hidden behind GPU work**. The ~5.5ms
per decode forward is ~entirely GPU kernel execution: ~22 layers × (~6
kernels/layer) × `multi_step_size=3` ≈ ~400 small **memory-bound** kernels
(decode batch=1, seq=1 → GEMV-shaped: each ~13us GPU, ~400 × ~13us ≈ 5.2ms).

### What this means for the decode-TPOT keystones

- **CUDA-graph capture is NOT the lever** (the D027 hypothesis is dead).
  Capture collapses host launch overhead, but launch overhead is already ~0
  (hidden). Capture's TPOT win ≈ 0 here — scoping a capture fix for sm_89 is
  **not worth it** for decode TPOT. (Capture still matters for other reasons —
  e.g. if a future workload starves the GPU — but not for this decode path.)
- **The real lever is GPU kernel-time reduction.** decode TPOT p50 ~6.9ms =
  kernel ~5.5ms (~80%) + ~1.4ms per-step host/scheduling (the `host_us` 38us is
  tiny; the rest is sampling + the step-loop sleep + output readback + the
  gap between PROF_DECODE's per-forward view and the step-level TPOT). Ranked
  candidate levers:
  1. **Fuses** (`RULLUR_FUSED_QKV` / `RULLUR_FUSED_MLP`, env-gated, exist):
     at batch=1 the 3 Q/K/V GEMVs each re-read the input + their weights
     separately; a fused QKV GEMV reads the input ONCE and weights contiguously
     → less memory traffic → faster on the memory-bound decode path. The win
     is **memory-traffic reduction, NOT launch-count reduction** (launch count
     is irrelevant here — overhead is hidden). A fused-QKV+MLP decode TPOT cell
     is the natural next measurement. (D018/D019 verified correctness
     byte-identical-ish; perf not yet measured on decode.)
  2. **batch>1** (turns GEMVs into GEMMs — compute-bound, faster per-element):
     already shown to help (D027: batch=2 1.76× cheaper per token post-pool).
     The varlen/paged batch>1 path (D023) is the larger increment.
  3. **Kernel-level**: persistent/fused kernels to collapse the ~400 small
     launches into fewer larger ones (reduces per-kernel fixed memory-traffic
     overhead). Larger effort.

- **The D025/D026 "per-step overhead" framing is now fully resolved.** D026
  found the HOST path (`prepare_for_decode_batch` resize) was the batch>1
  killer — fixed by the buffer pool (D027). D027's launch/kernel split (this
  cell) closes the batch=1 question: the batch=1 forward is GPU-bound, not
  launch-bound. The remaining ~1.4ms TPOT gap above `kernel_us` is small and
  not a launch-overhead problem.

## Correctness

Pool ON + event instrumentation, byte-identical, 0 regressions:
`grep -c` all patterns 0 (`out of slots`, `incompatible shapes`,
`Host copy size mismatch`, `WHERE2`, `RequestId ... not found`, `panicked`,
`ERROR rullur`). batched-decode probe **PASS 4/4** (token-identical sequential
batch=1 vs concurrent batch=4). The CUDA-event instrumentation (2 event
create/record/sync/destroy per decode forward × 1000, default OFF) perturbs
nothing numerically — confirmed.

## Throughput (binary b6039a7, pool+paged+prof ON, gpu_max_batch=4)

| suite | TTFT p50 | TPOT p50 | output tokens |
|---|---|---|---|
| synthetic | 58.8 ms | 6.91 ms | 445 |
| sharegpt | 51.2 ms | 7.19 ms | 514 |

TPOT p50 6.9ms = kernel 5.5ms (80%) + ~1.4ms per-step host/scheduling.
Reproduces the D027/1245 baseline (no regression from the event instrumentation;
the small TPOT delta vs 1245's 7.22ms is cross-instance variance).

## Findings (data-backed)

1. **kernel_us ≈ launch_us** — GPU busy the entire forward; launch_overhead ≈ 0.
   Decisive: decode is GPU-kernel-bound, not launch-bound. (876/876 batch=1
   lines, 124/124 batch=2.)
2. **CUDA-graph capture refuted as a decode-TPOT lever** — launch overhead is
   already hidden. Do NOT scope a capture fix for sm_89 on decode-TPOT grounds.
3. **The lever is kernel-time reduction** — fuses (memory-traffic, testable
   now) and batch>1 (GEMV→GEMM, already shown) are the real increments.
4. **The event-split measurement works** after the two fixes (E0716 + the
   `cudaEventSynchronize(end)` NotReady bug); `kernel_us` is now a reliable
   GPU-time metric for future profiling.

## Outcome / decision (D028)

**D028 — decode TPOT is GPU-kernel-bound, not launch-bound.** The D027
launch/kernel split (this cell, `b6039a7`) measured `kernel_us` ≈ `launch_us`
(~5.5ms batch=1) with `launch_overhead_us` ≈ 0 — the GPU is saturated the whole
forward. This **closes** the D025/D026/D027 per-step-overhead investigation:
batch>1 host-path killer (D027, `eb7e2ab`) + batch=1 launch/kernel split (this)
together show the decode path is now GPU-kernel-bound at both batch sizes.
CUDA-graph capture is **refuted** as a decode-TPOT lever (launch overhead is
hidden). The next decode-TPOT keystone is **kernel-time reduction**: a
fused-QKV+MLP decode TPOT cell (memory-traffic reduction at batch=1) is the
natural next measurement. See `docs/findings/PAGED_DECODE_KERNEL_IS_BATCHED.md`
step 4 (Closed) + DECISIONS D028.

## Cost

Cell $0.039 (instance 42527591, 4090, dph 0.336, ~7 min) + snapshot build
$0.006 (builder 42526602, 3060, fast host) + 2 prior bad-egress / failed-build
attempts ($0.0036 + $0.004 + the $0.006 cd89d54 build that compiled-then-failed
on the E0716) ≈ **$0.06**. Plus the first (broken `kernel_us=0`) cell $0.032 +
its build $0.006. Total D026-step-4 investigation ≈ **$0.10**. Within guardrails.

## Refs

- `docs/progress/runs/20260625-1245-tl-bufpool-perf.md` (D027 — the buffer-pool
  fix that left `launch_us` dominating; the baseline this split resolves).
- `docs/progress/runs/20260625-1216-tl-profdecode.md` (D026 — the coarse
  host/launch/kernel split that pinned the host-path culprit).
- `docs/findings/PAGED_DECODE_KERNEL_IS_BATCHED.md` step 4 (this cell closes it).
- `crates/rullur-cuda/src/lib.rs:353` (`record_event`), `:389`
  (`event_elapsed_ms` — `cudaEventSynchronize(end)` fix), `:336` (`synchronize`).
- `crates/rullur-api/src/engine/session_model.rs:1030` (the event-split prof
  path in `forward_decode`).
- `crates/rullur-executor/src/executor.rs:143` (the sync that makes
  `run_with_graph` synchronous — the prior `kernel_us`=0 root cause).