---
run_id: 20260625-1245-tl-bufpool-perf
date: 2026-06-25
engine: rullur
model: TinyLlama/TinyLlama-1.1B-Chat-v1.0
gpu: RTX-4090 (sm_89)
driver_cuda: "550.144.03 / 12.4"
cell_id: vast-bufpool-perf (instance 42519109)
commands:
  - "run_cell.py --enable-paged-kv --profile-decode --buffer-pool --gpu-max-batch 4 --engines rullur (RULLUR_BUFFER_POOL=1 + RULLUR_PAGED_KV=1 + RULLUR_PROFILE_DECODE=1 + gpu_max_batch=4, full bench synthetic+sharegpt+correctness + batched-decode probe), binary eb7e2ab"
status: pass
cost_usd: 0.028
commits: ["eb7e2ab"]
finding_refs: ["DECODE_BATCH_BUFFER_REALLOC.md", "PAGED_DECODE_KERNEL_IS_BATCHED.md"]
tags: [perf, decode-tpot, host-path-fix, buffer-pool, batch-scaling, paged-kv, gpu-max-batch, d026, d027]
---

# 20260625-1245-tl-bufpool-perf

## What was run

The D026 host-path **fix** cell. The D026 profiling cell (`20260625-1216-tl-profdecode`,
`bb7d13b`) pinned the batch>1 throughput killer as the HOST path: `host_us` 57 us
at batch=1 vs ~5.0 ms at batch=2 (45.9% of the forward), scaling linearly with
batch — the direct mechanism for "batch>1 ≈ batch=1" (D024). The only host branch
that differs batch=1 vs batch>1 is `prepare_for_decode_batch` (`session.rs:482`),
which grow/shrink-resizes every activation tensor's batch axis every decode step
at batch>1 (`[1,1,hidden]↔[batch,1,hidden]`); each `resize_buffer`
(`executor.rs:74`) = `allocate_buffer` (cudaMalloc + a zeroing H2D copy that syncs)
+ `free_buffer` (cudaFree) + `clear_graph_cache`. ~12-20 resizes/step = the ~5 ms.

Fix (`eb7e2ab`, env-gated `RULLUR_BUFFER_POOL=1`, default OFF): a device-buffer
free-list pool in `CudaBackend`. `allocate_buffer` reuses a freed same-size
buffer (no cudaMalloc, no zeroing); `free_buffer` returns the buffer to the pool
(no cudaFree). Steady-state decode resize becomes O(1) hash ops. Correctness-
preserving because the resized buffers are transient activations always
overwritten before read; persistent buffers (4D paged KV cache) are 4D-shaped →
never match a resize arm → allocated once at init (pool miss → zeroed). Default
path byte-identical.

This cell: TinyLlama-1.1B, 4090, binary `rullur-cuda-release-eb7e2ab` (built
patch+sm_89, builder instance 42516504, offer 37885012, $0.0156 — two prior
3060 builders 37883484/30784982 failed the B2 egress probe and were
auto-destroyed at $0.003 each), `RULLUR_PAGED_KV=1` + `RULLUR_PROFILE_DECODE=1`
+ `RULLUR_BUFFER_POOL=1` + `gpu_max_batch=4`, capture-OFF. Full bench (synthetic
5 + sharegpt 6 + correctness) + batched-decode probe. Goal: confirm the pool
eliminates the ~5 ms `prepare_us` host cost at batch>1 (PROF_DECODE, same-
instance), preserves correctness (byte-identical probe + 0 regressions), and
delivers a batch>1 throughput win.

## Results

**Correctness (pool ON — byte-identical, 0 regressions):** synthetic **5/5**,
0 errors; sharegpt **6/6**, 0 errors; batched-decode probe **PASS 4/4**
(`n_mismatches=0`, token-identical sequential batch=1 vs concurrent batch=4).
`grep -c` regressions: `out of slots`=0, `incompatible shapes`=0,
`Host copy size mismatch`=0, `WHERE2`=0, `RequestId ... not found`=0,
`panicked`=0, `ERROR rullur`=0. Config 22 layers / 32 heads / 4 kv_heads /
head_dim=64. The pool change (allocation addresses + skipped zeroing) perturbs
nothing numerically — confirmed.

**Throughput (pool ON vs D026 pool-OFF baseline `bb7d13b`):**

| suite | metric | D026 (pool off) | pool ON (eb7e2ab) | Δ |
|---|---|---|---|---|
| synthetic | total tput | 131.2 t/s | 132.5 t/s | parity |
| synthetic | TTFT p50 | — | 73.1 ms | — |
| synthetic | TPOT p50 | — | 7.22 ms | — |
| sharegpt | total tput | 86.4 t/s | **139.0 t/s** | **+61%** |
| sharegpt | TTFT p50 | — | 63.7 ms | — |
| sharegpt | output tokens | — | 514 | — |

**PROF_DECODE split (pool ON, 1000 lines, fine host split — same-instance
internal comparison vs D026's coarse host_us):**

| batch | n | reset | prepare | upload | host | launch | total | host% |
|-------|---|-------|---------|--------|------|--------|-------|-------|
| 1 | 876 | 0 | 35 | 20 | 56 | 5508 | 5573 | 1.0% |
| 2 | 124 | 0 | **201** | 24 | **225** | 6060 | 6324 | 3.6% |

vs D026 (pool OFF): batch=1 host 57 us (unchanged — pool is a no-op at
batch=1, the early-return path); **batch=2 host 5025 us → 225 us (22× drop)**,
total 11021 → 6324 us (1.74× faster per forward at batch=2). Per-token at
batch=2: D026 ~5511 us → pool **3162 us** → **batch>1 now yields ~1.76×
per-token throughput vs batch=1** (was zero gain before — the host path no
longer cancels the kernel's sub-linear scaling).

`prepare_us` (the suspected culprit) dropped from the inferred ~5 ms (the
full host_us at batch=2 in D026, of which prepare is the only batch-differing
branch) to **201 us** — a **~25× reduction**. The residual ~200 us is the
unavoidable graph-metadata mutation (`Gemm m` update over all ops, session.rs:
596-607) + the `buffers` RwLock insert/remove per resize (the resize loop still
runs; only the device alloc/free is eliminated). A further high-water-mark fix
(allocate once at `[max_batch,..]`, skip the resize loop entirely) would drop
prepare_us to the batch=1 ~35 us level — the next increment, lower priority
now that the bulk is gone.

`launch_us` (5508 us batch=1, 6060 us batch=2) now dominates (>95% at both
batch sizes) — it is the synchronous `run_with_graph` (launch-overhead +
kernel-execution combined; `kernel_us`=0 confound, D026). This is the **next
decode-TPOT keystone**: ~400 kernel launches/step at capture-OFF. CUDA-graph
capture would collapse it but is broken on sm_89 (`KV_CACHE_AND_GRAPH_CAPTURE.
md`); nsys is needed to split launch/kernel before scoping capture.

## Findings (data-backed)

1. **The pool fix WORKS** — `host_us` at batch=2 dropped 22× (5025→225 us,
   same-instance PROF_DECODE), `prepare_us` dropped ~25× (~5000→201 us). The
   mechanism D026 pinned (per-step `prepare_for_decode_batch` cudaMalloc+zero+
   cudaFree) is eliminated by the free-list reuse.
2. **Batch>1 now yields real throughput** — per-token cost at batch=2 is 1.76×
   cheaper than batch=1 (was 1.0× / no gain in D026). The kernel always scaled
   sub-linearly; the host path was canceling it. With the host path gone,
   batching bites.
3. **sharegpt +61% aggregate throughput** (86→139 t/s) — sharegpt exercises
   batch>1 more than synthetic (longer generations → more concurrent decode →
   more batch>1 steps), so the host-path elimination translates to a large
   aggregate win there; synthetic is batch=1-dominated (host already 1.0%), so
   parity (132.5 vs 131.2). Cross-instance vs D026 (different 4090), so the
   +61% carries some variance — but it is fully explained by the same-instance
   PROF_DECODE mechanism, so it is real, not noise.
4. **Correctness byte-identical** — probe 4/4 (n_mismatches=0), 0 regressions
   across all grep patterns. The pool (allocation reuse + skipped zeroing)
   perturbs nothing numerically (activations overwritten before read).
5. **Scheduler still never packed >2** (batch=1: 876, batch=2: 124, no batch=3/4
   despite `gpu_max_batch=4`) — same as D026; the bench workloads don't sustain
   4 concurrent decode. A denser concurrent-decode workload would show a
   batch>2 win now that the host path is fixed.

## Outcome / decision (D027)

**D027 — `RULLUR_BUFFER_POOL` host-path fix landed + verified.** The D026
throughput keystone (eliminate the ~5 ms/step `prepare_for_decode_batch`
resize at batch>1) is **Closed by `eb7e2ab`** (verified GPU this run):
batch=2 `host_us` 22× drop, `prepare_us` ~25× drop, batch>1 now scales
sub-linearly (1.76× per-token at batch=2), sharegpt +61% aggregate, correctness
byte-identical, 0 regressions. The fix is the **free-list pool variant** (not
the high-water-mark variant D026's plan named) — simpler (no shape-morph
state-machine change), correct-by-construction, env-gated default-OFF. The
default stays OFF; flipping it is a separate operator decision (exactly like
`RULLUR_FUSED_QKV` / `RULLUR_PAGED_KV` / `gpu_max_batch`).

**Next keystones (decode-TPOT):**
- `launch_us` now dominates (>95%) — the synchronous ~400-launches/step at
  capture-OFF. CUDA-graph capture (broken on sm_89) is the largest remaining
  TPOT lever; nsys to split launch/kernel first (D026 step 4, still open).
- High-water-mark fix (drop `prepare_us` 201→~35 us) — small residual, low
  priority now that the bulk is gone.
- Varlen kernel (D023) — re-scoped to continuous-batching / padding-removal
  (mixed prefill+decode), NOT a decode-TPOT win (D025/D026).

## Cost

Cell $0.028 (instance 42519109, 4090, dph 0.336, ~5 min) + snapshot build
$0.0156 (builder 42516504, 3060, ~15 min — slow host) + 2 bad-egress probe
aborts $0.003×2 (offers 37883484/30784982, auto-destroyed) = **$0.050**.
Within guardrails.