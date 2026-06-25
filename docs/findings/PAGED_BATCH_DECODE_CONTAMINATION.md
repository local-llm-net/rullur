# Finding: paged batch>1 decode contamination — concurrent decode loops on stale/fixed KV

## Status

**Closed by `68e6e71`** — **verified GPU** (run
`20260625-0808-tl-paged-batch4-reverify`, TinyLlama, 4090, binary
`rullur-cuda-release-68e6e71.tar.gz`): `verify_batched_decode.py` probe **PASS
4/4** (token-identical sequential batch=1 vs concurrent batch=4), 0 reshape, 0
`out of slots`, 0 `ERROR rullur`, 0 `WHERE2`, 0 `Host copy size mismatch`,
0 panic. The diagnostic dumps confirmed the fix mechanically: `PAGED_UPLOAD_DEBUG`
fired 5× (was 0 before) and the device `PAGED_DEBUG` readback showed fresh,
distinct, per-request `seq_lens` growing each step
(`[16,17,20,17]→[17,18,21,18]→[18,19,22,19]→[19,20,23,20]→[20,21,24,21]`,
vs the frozen `[13,0,0,0]` before) with distinct `block_tables` per request.
Temp diagnostics removed in `ed3d2c3`. `RULLUR_PAGED_KV` stays env-gated OFF;
`gpu_max_batch` default stays 1 — flipping both is now an **unblocked operator
decision** (exactly like `RULLUR_FUSED_QKV`/`RULLUR_FUSED_MLP`).

Opened by GPU run `20260624-1540-tl-paged-batch4-verify` (TinyLlama, 4090,
binary `05143b8`); the f3d3bdc diagnostic dump (instance 42402473) localized
it. **Root cause (found 2026-06-24):** `forward_decode()`
(`session_model.rs:926`) — the decode entry point the serving loop routes
through on the CUDA build — **lacked the paged upload block** (`set_input(2)
block_tables` / `set_input(3) seq_lens`) that `forward()` (`:706`) has. So at
decode the `PagedAttentionV2` op's `block_tables`/`seq_lens` device buffers
were never re-uploaded → frozen at the last **prefill** upload (request 1's
`seq_lens=[13,0,0,0]` + `block_tables[0]=[30,31,32,33]`) → the paged kernel
read a single-request prefill state for a 4-request decode batch → garbage
attention → the `\nWHERE2.` stuck loop (probe FAIL 4/4, not 3/4 — re-read of
the dump showed all four collapse). The empirical proof: the host-side
`PAGED_UPLOAD_DEBUG` (which lives INSIDE `forward()`'s upload block) **never
fired** (`count=0`), while the device-side `RULLUR_PAGED_DEBUG` readback fired
at batch=4 with the frozen prefill `seq_lens` — confirming decode used
`forward_decode` (no upload), not `forward` (has upload).

**Why decode routes through `forward_decode`:** `use_cuda_graphs =
backend.backend_type().is_cuda()` (`construction.rs:355-363`, commit
`3df016d0`) is unconditionally **true** on the CUDA build, **independent of
`RULLUR_DISABLE_CUDA_GRAPH`** (which only controls
`cuda_backend.set_graph_capture_enabled(false)` — whether capture is
attempted, not which method runs). So `step_chunked.rs:339-357` selects
`forward_decode` for every decode step on CUDA; `run_with_graph` then falls
back to plain `run()` since capture is off.

**Fix (`68e6e71`):** extract the upload into
`SessionBackedModel::upload_paged_state(batch, block_tables, seq_lens,
total_seq_len)` and call it from **both** `forward()` (replacing the inlined
block) and `forward_decode()` (new call after `set_input(1)`). This
eliminates the asymmetry permanently — the paged per-step state is uploaded
regardless of which decode entry the scheduler picks. No-op when
`self.paged_kv == false`, so the default unpaged path stays byte-identical.
The temporary diagnostics (`PAGED_UPLOAD_DEBUG`, device `RULLUR_PAGED_DEBUG`,
`PAGED_HOST_DEBUG`) are kept for the re-verify run and removed in a follow-up
commit once the probe passes.

The earlier "3-of-4 / last correct" framing was a misread of the first dump;
the f3d3bdc dump shows all four collapse to a single-request **prefill**
state. The exhaustive static analysis below correctly exonerated every
isolated component — the bug was the *routing* (decode never reached the
upload), not any of them.

### Reconciliation with D021 (batch=1 paged "verified")

`forward_decode` has lacked the paged upload since the **Initial commit**
(`3df016d`, `2026-05-20`), and the `use_cuda_graphs=is_cuda()` routing has
selected it for decode since then too. So D021's batch=1 paged verify (binary
`89ea2e8`, run `20260623-2345-tl-pagedkv-fixverify`) **also** routed batch=1
decode through the upload-less `forward_decode`. Its verdict was
`AMBIG_fpnoise_shared_prefix` with **`n_same=0/5`** (NOT byte-identical to the
flat `FlashAttention` control), interpreted at the time as FP-noise from the
different decode kernel. The stale-seq_lens mechanism refrates that: at
batch=1 the frozen `seq_lens[0]`/`block_tables[0]` are the **same request's**
prefill values (self-consistent, off-by-one — the read sees a context that
never grows past `prompt_len`), producing the "varied-but-repetitive
structured" output D021 misread as FP-noise — NOT the catastrophic
wrong-request block read that batch=4 triggers. So D021's `n_diverge_from_
char0=0` (common prefix from the byte-identical prefill) held, but its
`n_same=0/5` was the contamination signature, not FP-noise. The fix
(`68e6e71`) resolves **both** batch=1 and batch>1.

**Re-verify CONFIRMED (2026-06-25, run `20260625-1128-tl-pagedkv-batch1-reverify`,**
**binary `68e6e71`):** batch=1 paged-ON vs paged-OFF (flat `FlashAttention`)
token-identity A/B returned `AMBIG_fpnoise_shared_prefix` with **`same=2/5`**
(up from D021's `0/5`) and **`diverge-from-char0=0`** (unchanged — prefill
byte-identical, no wiring bug). The 3 non-identical prompts share common
prefixes of 334 / 125 / 63 chars before diverging — the decode-kernel FP-noise
class (`paged_attention_v2_kernel` vs `launch_flattened_attention_decode_gqa_
fp32` over the flat cache; same math, different FP accumulation order → near-tie
argmax flips on some decode steps). The `0/5 → 2/5` shift is the predicted
cleaner agreement: D021's `0/5` was the frozen-`seq_lens` off-by-one, not
FP-noise. The paged path at batch=1 is now **correct** (`diverge-from-char0=0`);
the residual `3/5` non-identity is genuine decode-kernel FP-noise, acceptable
for an env-gated experiment (same class as the QKV/MLP fuse A/Bs).

## Symptom

`verify_batched_decode.py` (4 fixed greedy temperature=0 **raw, un-chat-templated**
prompts, `max_tokens=48`): SEQUENTIAL phase (batch=1, scalar `active_batch_idx`
path = reference) vs CONCURRENT phase (batch=4, per-request launch loop = path
under test); byte-identical per prompt = PASS.

- **Crash gone** (`05143b8` fix): 0 reshape, 0 `out of slots`, 0
  `RequestId not found`, rc=0, config correct (22/32/4/64).
- **Probe FAIL 3/4**: concurrent outputs diverge from the sequential reference
  for prompts 0,1,2; prompt 3 (last in batch) matched.
- Concurrent outputs collapse to `\nWHERE2.\nWHERE2.\nWHERE2.…` (prompts 0,1,2
  nearly identical; prompt 0 has 4 leading `\n`, prompts 1,2 have 1). This is
  the classic **stale/fixed-KV decode loop**: attention reads the same KV
  context every step → model emits a fixed token → loops.
- The SEQUENTIAL outputs are ALSO garbage (`[s]\n[INSTALL]`, `[system/system/system`)
  — that is **expected**: TinyLlama-1.1B-Chat on raw un-templated prompts behaves
  as a base model. The sequential phase is the deterministic *reference*, not
  "correct text." The bug is that concurrent produces a *different* (looping)
  output. So this is NOT "model/weights wrong" — batch=1 is the deterministic
  anchor and batch>1 diverges from it.

## What is ruled out (verified by direct code inspection this session)

All of these are correct in isolation:

1. **Scatter kernel** `paged_kv_cache_scatter_fp32` (`attention_helpers.cu:183`):
   `b = idx/(seq_len*kv_hidden)`, `cache_start = seq_lens[b]-seq_len` (post-step
   total), `physical_block = block_tables[b*max_num_blocks_per_seq+block_idx]`,
   `dst = layer_idx*num_blocks*block_size*kv_hidden + physical_block*block_size*kv_hidden
   + block_offset*kv_hidden + d`, `src = b*seq_len*kv_hidden + t*kv_hidden + d`.
   Per-request, per-layer, per-block. Correct for batch>1.
2. **Read kernel** `paged_attention_v2` (`paged_attention.cu`):
   `batch_idx = blockIdx.x`, `seq_lens[batch_idx]`, `block_tables[batch_idx*
   max_num_blocks_per_seq+block_idx]`, `q_offset = (batch_idx*num_heads+
   head_idx)*HEAD_DIM`, grid `dim3(batch_size, num_heads)`. Correct.
3. **Decode launch args** (`lib.rs:2511-2528`): `batch_size, layer_idx, num_blocks,
   max_num_blocks_per_seq` all passed; scatter runs unconditionally before the
   read (so IF execution reaches here, the cache IS updated).
4. **Validation** (`lib.rs:2265-2432`): passes for batch>1 decode (Q `[batch,1,
   NHD]`, seq_lens `dims[0]>=batch`, block_tables `dims[0]>=batch && dims[1]==
   max_num_blocks_per_seq`, 4D cache dims/layer_idx/kv_hidden). So the
   `UnsupportedOp → Ok(false)` CPU-bridge swallow (`lib.rs:864`) is NOT
   triggered — the native paged path runs.
5. **forward() upload** (`session_model.rs:706-760`): per-request block_tables
   (row b = `block_tables[b]` padded with 0 to `max_num_blocks_per_seq`, rows
   `batch..max_batch` zero-padded for exact-sized copy) + per-request
   post-step-total seq_lens (`seq_lens[b]`, distinct per request — NOT the
   batch=1 request-0 broadcast). Values correct.
6. **Block allocator** (`block_manager.rs::allocate`, `free_blocks.pop_front`):
   distinct physical blocks per request — no cross-request block overlap.
7. **Chunked scheduler allocation** (`chunked_prefill.rs:365`):
   `kv_cache.allocate(id, total_len)` where `total_len = prompt_tokens.len() +
   max_tokens` — so blocks ARE populated at schedule time, distinct, sized for
   the FULL generation. (The earlier "chunked path never allocates" hypothesis
   was DISPROVEN.)
8. **PagedState sizing** (`LlamaModel::with_max_batch(metadata, N)` →
   `construct(..,N)` → `PagedState.max_batch=N`): `num_blocks = max_batch *
   ceil(max_seq_len/block_size)`, `block_tables [max_batch, max_num_blocks_per_seq]`,
   `seq_lens [max_batch]`. Threaded via `build_graph_for_metadata(.., gpu_max_batch)`
   (the `05143b8` fix — was on the dead `build_graph` before).
9. **seq_lens / positions growth** (`step_chunked.rs:262-263`):
   `positions = initial_seq_len-1+step_idx`, `seq_lens = initial_seq_len+step_idx`
   (post-step total, per-request, `initial_seq_len` captured once before the
   multi-step loop as `prompt_len+gen_len`). Consistent with the scatter's
   post-step-total convention.
10. **Shape-morph exclusion** (`prepare_for_decode_batch`, `session.rs:482`):
    resizes ONLY `[1,1,hidden]`/`[1,1]`/`[1,hidden]` activations. The rank-4
    4D K/V cache matches no arm → NOT resized → persists across steps (not
    reallocated/zeroed). `block_tables` (rank-2 last>1) + `seq_lens` (rank-1)
    are classified as weights → excluded from the morph. So the persistent 4D
    cache survives decode steps.

## Suspects still open (for the gpuemu / runtime root-cause)

- A **cross-step state bug** the single-call gpuemu harness may miss
  (`docs/gpuemu-rullur-recommendations.md` R1): e.g. the scatter writes
  correctly per-call but the READ sees a cache that hasn't actually advanced
  between steps (a buffer-aliasing / stream-sync / persistent-buffer issue
  between the scatter write and the read within one `execute_paged_attention_
  v2_native` call, OR across the 22 per-layer invocations).
- A subtle **block_table VALUE bug at batch>1** that inspection can't catch
  without the real `BlockAllocator` state (gpuemu's synthetic block_tables
  wouldn't reproduce it): e.g. the padding-zero rows or a row-stride mismatch
  making requests 0,1,2 read overlapping/zero (block 0) physical blocks while
  request 3 (last) reads its own. The "3 of 4 collapse, last is correct"
  pattern is consistent with the first N-1 requests' tables being misindexed.
- **seq_lens post-step vs pre-step** at the FIRST decode step for batch>1
  (the `initial_seq_len = prompt_len+gen_len` capture vs when gen is updated).

## Related

- `PAGED_KV_EXECUTION_DISCONNECT.md` — the LARGE keystone (Closed by `6e44f4e`
  for batch=1). This finding is the batch>1 follow-on: variable-length
  multi-request batching was explicitly out of the first slice's scope.
- `DECODE_BATCH_INPUT_IDS_RESIZE.md` — the flat-cache batch>1 decode fix
  (`9942210`/`de4868c`, probe PASS 4/4). The flat path is correct at batch>1;
  only the paged delta (4D cache + scatter + PagedAttentionV2 + block_tables/
  seq_lens upload) is suspect here.
- `20260624-1540-tl-paged-batch4-verify.md` — the verify run.

## Plan

1. ~~Run `gpuemu/diff_fuzz_paged.py`~~ — bypassed: the f3d3bdc device+host
   diagnostic dump localized the bug empirically without the gpuemu harness.
2. ~~Add targeted instrumentation~~ — done (`f3d3bdc`: device `RULLUR_PAGED_DEBUG`
   readback in `lib.rs` + host `PAGED_HOST_DEBUG` in `step_chunked.rs` + host
   `PAGED_UPLOAD_DEBUG` at the `set_input(2/3)` call site). The dump showed
   `PAGED_UPLOAD_DEBUG` never fired while device `PAGED_DEBUG` fired at batch=4
   with frozen prefill `seq_lens` → decode used `forward_decode` (no upload).
3. **Apply fix → rebuild → re-verify.** Fix applied (`68e6e71`); snapshot
   building (`sm_89`); re-verify cell next. On PASS 4/4: append DECISIONS D022,
   update the CLAUDE.md `RULLUR_PAGED_KV` bullet, remove the temp diagnostics,
   close this finding fully.