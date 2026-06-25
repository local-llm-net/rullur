# Finding: paged decode kernel IS batched — D024's "per-request launch loop" mechanism is the flat path only

## Status

**Open (re-framing, not a defect).** No code bug. This finding corrects the
mechanism attribution in DECISIONS D024 / run
`20260625-1143-tl-paged-batch4-perf.md` and re-scopes the next throughput
increment. The D024 *conclusion* (paged-batch4 ≈ paged-batch1 throughput) is
correct; the *cause* is **per-step overhead**, not a per-request launch loop.

## What D024 claimed (the mechanism to correct)

D024 / `20260625-1143-tl-paged-batch4-perf.md` framed the missing throughput win
as: "batch>1 today is correctness-only, not a throughput win... batch>1 decode
is a **per-request launch loop** with `batch_size=1` launched N times — NOT a
true batched kernel — so the N requests run serially per step with no
parallelism gain." It then concluded the varlen kernel (D023 L-step) is "the
**only** path to ANY batch>1 throughput gain."

## What the code actually does (paged path)

The paged decode path launches the attention kernel **once** with the full
decode batch — it is a true batched kernel, not a per-request loop:

1. `step_chunked.rs:240-283` builds ONE decode batch of `decode_batch_size`
   requests (per-request `input_ids`/`positions`/`block_tables`/`seq_lens`)
   and calls `self.model.forward_decode(...)` **once** with the whole batch.
2. `SessionBackedModel::forward_decode` (`session_model.rs:906`) calls
   `upload_paged_state(batch_size, ...)` (`:972`) then
   `session.run_with_graph(batch_size)` (`:1001`).
3. The graph (built by the paged decomposer under `RULLUR_PAGED_KV=1`) contains
   `MicroOpType::PagedAttentionV2` ops per layer.
4. The dispatch arm (`rullur-cuda/src/lib.rs:741-754`) routes each
   `PagedAttentionV2` op → `execute_paged_attention_v2_native` (`lib.rs:2241`).
5. `execute_paged_attention_v2_native` decode branch (`lib.rs:2511-2528`) calls
   `ffi::launch_paged_attention_v2_fp32(..., batch_size as i32, ...)` **once**.
6. The kernel `paged_attention_v2_kernel` (`paged_attention.cu:395`) has grid
   `dim3(batch_size, num_heads)` — one block per `(request, head)`, Q in shared
   memory, KV split across `NUM_WARPS_V2=8` warps, warp-level online softmax
   with cross-warp reduction. **Batched + parallelized across batch and heads.**

For TinyLlama (32 heads): batch=1 → 32 blocks (underfills a 4090's 128 SMs);
batch=4 → 128 blocks (fills it). So on the kernel side, batch=4 should give
~4× the attention parallelism vs batch=1's 25% occupancy.

## Where the "per-request launch loop" actually lives

The per-request launch loop is in **`execute_flash_attention_native`**'s decode
branch (`rullur-cuda/src/lib.rs:1936-2016`, the `staged_slots` loop, D011 step
3) — the **flat `CudaKVCache`** path. It launches `batch_size=1` N times,
slicing Q/output at Q-row `b`. This is the FLAT path (`RULLUR_PAGED_KV=0`),
NOT the paged path. D024's framing was carried over from the flat D011 design
and mis-applied to the paged path.

The D024 run used `RULLUR_PAGED_KV=1` + `gpu_max_batch=4`, so it exercised the
**batched** paged kernel, not the flat per-request loop. The measured parity
(batch4 135.1 vs batch1 142.4 t/s synthetic, within cross-instance variance)
is therefore NOT explained by a per-request launch loop.

## The real bottleneck (hypothesis — needs a profiling cell to confirm)

TinyLlama-1.1B decode TPOT p50 is **~7 ms** on a 4090 (run
`20260625-1143-tl-paged-batch4-perf`, both batch=1 and batch=4; established
baseline `20260618-1318` 7.5 ms, `20260618-2345` 7.83 ms). For a 1.1B-param
model on a 4090, the raw attention + GEMM kernel time for one decode step is
sub-millisecond; **~7 ms TPOT is dominated by per-step overhead**, not the
attention kernel. Plausible overhead sources:

- **Kernel-launch overhead.** 22 layers × (~6 kernels/layer: QKV GEMM, RoPE,
  scatter, attention, gate/up/down GEMMs, SwiGLU) × `multi_step_size=3` decode
  forwards/step ≈ ~400 kernel launches per `step()`. At ~5-10 µs/launch
  (capture OFF, `RULLUR_DISABLE_CUDA_GRAPH=1`) that is ~2-4 ms of pure launch
  overhead per step — a large fraction of the 7 ms TPOT. **CUDA-graph capture
  is broken on sm_89** (`KV_CACHE_AND_GRAPH_CAPTURE.md`) so this is currently
  unfixable via capture.
- **Host round-trips per step.** The shape morph (`prepare_for_decode_batch` /
  `restore_decode_shapes`, `session.rs:416-455`), `set_input` uploads
  (input_ids, positions, block_tables, seq_lens), and any host-side
  extract/save-KV round-trip (`session_model.rs`) add per-step host work
  serialized with the GPU stream.
- **The 1ms step-loop sleep** (`step_loop.rs:167`) fires when `has_pending()`,
  but with `multi_step_size=3` one step yields 3 tokens → ~0.33 ms/token floor
  — negligible vs 7 ms TPOT, so **not** the dominant term.

In this regime, batch=4 does ~4× the attention-kernel work in one launch but
the **per-step overhead is fixed** (launch overhead + host round-trips scale
with layers × multi_step, not with batch), so the kernel speedup is diluted by
the overhead floor → aggregate ≈ batch=1. This matches the measurement without
invoking a per-request launch loop.

## Why this re-scopes the keystone

D024 framed the **varlen prefix-attention kernel** (D023 L-step) as "the only
path to ANY batch>1 throughput gain" because it believed the paged path
serialized requests via a per-request loop. Since the paged path is already
batched, that justification does not hold. The varlen kernel's actual value is
the **continuous-batching / padding-removal** win (mixed prefill+decode in one
forward, no `max_seq_len` padding, fewer host round-trips per token) — a real
but different win, NOT "the only path to batch>1 throughput."

The **throughput keystone is therefore not uniquely the varlen kernel.** Two
candidate keystones, ranked by expected impact on the 7 ms TPOT:

1. **Per-step overhead reduction** (likely the dominant term):
   - Fix CUDA-graph capture for the static-shape decode path (the capture bug
     is the `input_ids` static-buffer collision, `KV_CACHE_AND_GRAPH_CAPTURE.md`;
     capture-OFF is the current workaround). Capture would collapse the ~400
     launches/step into ~1 graph launch → likely the single largest TPPT win.
   - Reduce host round-trips (fuse uploads, keep buffers GPU-resident).
2. **Varlen mixed prefill+decode kernel** (D023): removes padding + fuses
   prefill/decode forwards → helps TTFT (prefill) and concurrent prefill+decode
   throughput, less direct impact on decode-only TPOT.

A **profiling cell** (`nsys`/`ncu` around `session.run_with_graph`) is needed
to split decode-TPOT into kernel-time vs launch-overhead vs host-round-trip
before committing to either keystone. Until that measurement, do NOT author the
varlen kernel on the D024 premise (it was "the only path" only under the wrong
mechanism).

## Reconciliation with D024 / D023

- D024's **conclusion stands**: paged-batch4 ≈ paged-batch1; flipping
  `RULLUR_PAGED_KV` + `gpu_max_batch` is a robustness/correctness-under-load
  decision, not a throughput decision. **No operator default flip for
  throughput** (unchanged).
- D024's **mechanism is corrected**: not a per-request launch loop (that is the
  flat path); the paged decode kernel is batched. The no-win cause is per-step
  overhead, evidenced by the 7 ms TPOT for a 1.1B model.
- D023's **varlen kernel is re-scoped**: from "the only path to batch>1
  throughput" to "the continuous-batching / padding-removal win." It remains a
  valid increment toward vLLM parity but is no longer the unique throughput
  keystone; per-step overhead reduction (esp. CUDA-graph capture for decode)
  is a competing, possibly larger, keystone.

## Profiling result (D026, 2026-06-25) — hypothesis PARTIALLY confirmed + host-path culprit pinned

Profiling cell `20260625-1216-tl-profdecode` (binary `bb7d13b`, paged ON,
`gpu_max_batch=4`, full bench, $0.034) with env-gated `RULLUR_PROFILE_DECODE=1`
split each decode forward into host_us / launch_us / kernel_us. **Bench
reproduces D024** (synthetic 131.2 t/s, sharegpt 86.4 t/s) — no regression from
the env-gated instrumentation.

**Per-forward p50 (1000 lines):**

| batch | n | host | launch | kernel | total |
|-------|---|------|--------|--------|-------|
| 1 | 876 | 57 us (1.3%) | 5416 us (98.7%) | 0 us | 5.5 ms |
| 2 | 124 | 5025 us (45.9%) | 5976 us (54.1%) | 0 us | 11.0 ms |

**What it confirmed:**
- **Per-step overhead dominates batch>1** — host_us is 57 us at batch=1 but
  **~5.0 ms at batch=2** (45.9% of the forward). The host path, not the kernel,
  is the batch>1 throughput killer.
- **Per-forward scales LINEARLY with batch** (5.5→11.0 ms for 1→2) — the direct
  mechanism for "batch>1 ≈ batch=1" (per-token cost constant → zero throughput
  gain from batching).
- **The graph path (launch+kernel) parallelizes SUB-LINEARLY** (5416→5976 us,
  +0.56 ms for 2× batch) — the paged kernel already handles batch>1 near-
  constant; the GPU is NOT saturated at batch=1 (32 blocks / 128 SMs). **The
  varlen kernel is NOT needed for decode-only batch>1 throughput** — positively
  refuted by measurement (the D024/D025 framing is dead).

**What it refuted / left open:**
- For **batch=1** the host path is only 1.3%; the synchronous graph execute
  dominates. The per-step-overhead hypothesis (D025) is a batch>1 phenomenon,
  not a batch=1 one.
- **`run_with_graph` is synchronous** — `kernel_us` = 0 (the added
  `backend.synchronize()` is a no-op; the graph execute already blocks). So
  `launch_us` is launch-overhead + kernel-execution *combined*; the intended
  launch/kernel split failed. nsys is needed to split them.

**The host-path culprit (strong candidate, to confirm):** the only host-path
branch that differs between batch=1 and batch>1 is `prepare_for_decode_batch`
(`crates/rullur-executor/src/session.rs:482`): `batch<=1` returns early (no
resize → 57 us); `batch>1` **resizes every activation tensor's batch axis every
step** (`[1,1,hidden]→[batch,1,hidden]`, device buffer realloc +
`clear_graph_cache`, with shapes restored to `[1,..]` after each forward then
re-grown next step). Device alloc/free almost certainly synchronizes the stream
→ ~5 ms. **Fix (S/M-sized): allocate activation buffers once at
`[gpu_max_batch, 1, ..]` and slice per batch instead of grow/shrink every
step** → no per-step realloc/sync → batch>1 would scale sub-linearly (the kernel
already does) → real throughput gain. Far smaller than the L-sized varlen
kernel.

**Scheduler never packed >2** (only batch=1/2 observed despite `gpu_max_batch=4`)
— the bench workloads don't sustain 4 concurrent decode; a throughput cell needs
a denser concurrent-decode workload to show a batch>2 win.

## Verification plan (next)

1. ~~Profiling cell~~ — DONE (D026 above; per-step overhead confirmed for
   batch>1, host-path culprit pinned, varlen kernel refuted for decode-TPOT).
2. ~~Finer-grained host timing~~ — superseded: the e85489a finer-grained build
   aborted on bad-egress hosts, so the fine `prepare_us` split was first
   measured on the **fix** cell `20260625-1245-tl-bufpool-perf` (`eb7e2ab`,
   which includes the e85489a split) WITH the pool ON — `prepare_us`=201 us at
   batch=2 confirms the resize loop was the cost (and that it is now cheap).
3. ~~If confirmed: implement the fix~~ — DONE. The host-path fix landed as
   **`eb7e2ab`** (env-gated `RULLUR_BUFFER_POOL=1`, default OFF) — the
   **free-list pool variant** (not the high-water-mark variant named above;
   simpler, no shape-morph change). Verified GPU run
   `20260625-1245-tl-bufpool-perf`: batch=2 `host_us` 5025→225 us (22× drop),
   `prepare_us` ~5000→201 us (~25× drop), batch>1 now 1.76× cheaper per token
   than batch=1, sharegpt +61% aggregate, probe 4/4 byte-identical, 0
   regressions. See `docs/findings/DECODE_BATCH_BUFFER_REALLOC.md` (Closed by
   `eb7e2ab`) + DECISIONS D027.
4. ~~**nsys on the batch=1 path** to split launch/kernel~~ — DONE via CUDA events
   (no nsys needed). `7a9e542`+`b6039a7` added a CUDA-event pair around
   `run_with_graph` in `forward_decode`; `cudaEventElapsedTime` yields true GPU
   kernel-execution time (`kernel_us`), and `launch_overhead_us = launch_us −
   kernel_us`. Verified GPU run `20260625-1339-tl-profdecode-gpu` (TinyLlama,
   4090, `b6039a7`): batch=1 `launch_us` p50=5514us, `kernel_us` p50=5520us,
   **`launch_overhead_us` p50=0**; batch=2 launch=6055us, kernel=6060us,
   overhead=0. **The GPU is busy essentially the entire `launch_us`** — decode
   TPOT is GPU-kernel-bound, NOT launch-bound. The ~5.5ms is ~400 small
   memory-bound GEMV kernels (batch=1, seq=1). **CUDA-graph capture is REFUTED
   as a decode-TPOT lever** (launch overhead is already hidden behind GPU work)
   — do NOT scope a capture fix for sm_89 on decode-TPOT grounds. The real
   lever is kernel-time reduction (fuses for memory-traffic, batch>1 for
   GEMV→GEMM). See DECISIONS D028. (The D027 "launch_us dominated by launch
   overhead → capture is the lever" hypothesis is dead.) **The fuse A/B named
   here was run (D029, `20260625-142750-tl-fuseddecode-ab`): fuses ON gave only
   −2.9% / −0.9% kernel_us (batch=1/2) — NOT a meaningful decode-TPOT win; the
   fuse default stays OFF for throughput.** See DECISIONS D029.
5. **Varlen kernel** (D023) stays queued — scoped to its actual value
   (continuous-batching / padding-removal: mixed prefill+decode in one forward),
   NOT a decode-TPOT win. Lower priority than the (now-closed) host-path fix.

## Refs

- `docs/progress/runs/20260625-1143-tl-paged-batch4-perf.md` (D024 — the run
  being re-framed; its throughput table + the "per-request launch loop" claim).
- `docs/progress/DECISIONS.md` D023 (varlen kernel scoping), D024 (perf cell).
- `docs/findings/PAGED_KV_EXECUTION_DISCONNECT.md` (paged bridge, Closed).
- `docs/findings/KV_CACHE_AND_GRAPH_CAPTURE.md` (capture broken on sm_89 —
  the unfixable-via-capture caveat for the launch-overhead keystone).
- `crates/rullur-cuda/src/lib.rs:1936-2016` (flat per-request loop),
  `:2241-2528` (batched paged dispatch + launch).
- `crates/rullur-cuda/src/paged_attention.cu:395` (batched paged v2 kernel,
  grid `dim3(batch_size, num_heads)`).
- `crates/rullur-api/src/engine/step_loop.rs:167` (1ms step sleep — not the
  dominant term).