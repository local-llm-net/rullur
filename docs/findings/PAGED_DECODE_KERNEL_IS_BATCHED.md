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

## Verification plan (next)

1. **Profiling cell** (no new kernel): `nsys profile` around a TinyLlama decode
   loop, paged ON, `gpu_max_batch=1` and `=4`. Split TPOT into
   kernel-time / launch-overhead / host-round-trip. Confirms the hypothesis
   above (per-step overhead dominates) and ranks the two keystones.
2. **If launch overhead dominates**: scope a CUDA-graph-capture fix for the
   static decode shape (the `input_ids` static-buffer collision) — potentially
   the largest single TPOT win, and it would also make batch>1 throughput win
   visible (the kernel speedup would no longer be diluted by a launch floor).
3. **Varlen kernel** (D023) stays queued behind the profiling result.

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