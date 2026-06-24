# Finding: paged batch>1 decode contamination — concurrent decode loops on stale/fixed KV

## Status

**Open — P0 for the paged-throughput path.** Paged batch>1 decode RUNS (the
prior crash is fixed) but is NOT correct: the `verify_batched_decode` probe
FAILS 3/4 with a stale-cache decode loop at batch>1 only. `RULLUR_PAGED_KV`
stays env-gated OFF; `gpu_max_batch` default stays 1 until this is fixed and
re-verified.

Opened by GPU run `20260624-1540-tl-paged-batch4-verify` (TinyLlama, 4090,
binary `05143b8`). Root cause NOT yet identified — exhaustive code inspection
exonerates every isolated component (below); this is an integration bug only
visible at runtime with real data. Next step: the gpuemu empirical oracle
(`gpuemu/diff_fuzz_paged.py`) with a batch>1 multi-step scatter-then-read test.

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

1. Run `gpuemu/diff_fuzz_paged.py` on a rented CPU cell (numpy-only, no GPU)
   with a batch>1 + multi-step scatter-then-read test (extend the harness if
   it only fuzzes single calls — R1). Verdict: kernel-math PASS at batch>1 →
   bug is integration (upload/timing/aliasing); kernel-math FAIL → fix the
   kernel.
2. If integration: add targeted instrumentation to the serving path (dump
   per-request block_tables/seq_lens values + a cache-readback check) and
   re-run a cell to localize.
3. Apply fix → rebuild → re-run `20260624-1540-tl-paged-batch4-verify`. On
   PASS: append DECISIONS D022, update the CLAUDE.md `RULLUR_PAGED_KV` bullet,
   close this finding.