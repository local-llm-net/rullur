# Finding: paged-KV execution disconnect — batching + prefix caching gated; latent decode-corruption landmine

## Status

**Partially closed — MEDIUM increment done, LARGE keystone still open.**

**MEDIUM increment (decode-only static batching on the flat `CudaKVCache`) —
Closed by `9942210` + `de4868c`** (verified GPU run
`20260622-1851-tl-batch4-reverify`, TinyLlama-1.1B, 4090, `gpu_max_batch=4`):
the per-request decode/RoPE launch loops (`9942210`) + the resize-before-
`set_input` order fix (`de4868c`, the `d09e520` class completed for the decode
batch dimension — see `DECODE_BATCH_INPUT_IDS_RESIZE.md`) together make
batch>1 decode **correct** (probe PASS 4/4, token-identical batch=1 vs batch=4)
**and faster** (synthetic TTFT -28%, aggregate throughput +19%). `gpu_max_batch
> 1` is unblocked for decode-only static batching (the default stays 1; the flip
is a separate operator decision). The latent decode-corruption landmine below
is removed.

**LARGE keystone (paged-KV bridge) — still Open.** The paged-KV
*infrastructure* is almost entirely built and live, but the production CUDA
model backend still bypasses it — so **prefix caching is inert on CUDA** (and
wrong-output on the non-default `step_continuous` path), and the
**`PagedAttentionV2` CUDA kernel is built but unreachable** from the live
graph. The keystone fix remains: route the CUDA backend's attention through
the `PagedKVCache` **block tables** (4D paged layout + `PagedAttentionV2`),
which unlocks variable-length batching (no padding) + zero-copy prefix
caching — the next throughput increment toward vLLM parity, separate from
the MEDIUM decode-only increment just landed.

The **keystone fix**: route the CUDA backend's attention through the
`PagedKVCache` **block tables** instead of contiguous per-request
`CudaKVCache` slots — consume `block_tables` in `SessionBackedModel::forward`
(currently `_block_tables`, unused), emit `MicroOpType::PagedAttentionV2` in
the graph (currently no builder emits it), and back `PagedKVCache` with GPU
memory. The paged-attention kernel already exists and is FFI-wired
(`rullur-cuda/src/paged_attention.rs`, `paged_attention.cu`,
`lib.rs:734-758,1836-1954`) — it is simply never invoked. **One effort
unlocks three things:** continuous batching with variable-length sequences
(no padding), zero-copy prefix caching, and the latent decode-corruption
landmine below.

## HEAD re-verification (2026-06-23, post MEDIUM + fuse work)

Re-mapped against HEAD `87d92ea` (after the MEDIUM decode-batching increment
`9942210`/`de4868c`, the `RULLUR_FUSED_QKV`/`RULLUR_FUSED_MLP` fuses, and the
P3 teardown fix `3d611b5`). The LARGE section below is **confirmed current** —
the gap is unchanged. Three clarifications from a fresh trace of the live
attention launch calls (`execute_flash_attention_native`,
`rullur-cuda/src/lib.rs:1812`):

1. **The live serving attention path is head_dim-agnostic + GQA-aware.** Both
   prefill (`launch_flattened_attention_gqa_fp32`, `lib.rs:386,405`) and decode
   (`launch_flattened_attention_decode_gqa_fp32`/`_bf16_cache`,
   `lib.rs:208,343,360`) use the `flattened_attention_gqa` family
   (`attention_helpers.cu`), which loops `for (int d = 0; d < head_dim; d++)` at
   runtime and is GQA-grouped. So head_dim=96 (Phi-3) IS handled correctly on
   the live path — confirming the `#14` conclusion ("kernels head_dim-agnostic;
   correctness ANSWERED"). The 64/128-only `flash_attention_v2_forward`
   (`flash_attention_v2.cu:445-455`, `else { fprintf("unsupported
   head_dim=%d") }` that launches nothing) is a **separate, non-live-path**
   kernel (the `#14` P2 dead-code-cleanup target) — NOT a live-path bug. Do
   NOT file a "head_dim=96 broken" finding for the live path; it was verified
   false on `2026-06-23` by tracing the actual launch calls.
2. **The real bridge-specific kernel risk is GQA in the *paged* kernel, not
   head_dim.** `paged_attention.cu` indexes K/V with `num_heads` only (no
   `num_kv_heads` grouping) — correct only for MHA. The bridge's
   `PagedAttentionV2` emission for Llama-3/Phi-3/Qwen-2.5 (all GQA) requires a
   kernel-side GQA fix. head_dim=96 in the paged kernel is fine (it already
   loops `d < head_dim` at runtime). This is step (4) in the "Minimal wiring"
   list below.
3. **`PagedKVCache` layout note.** The docstring claims 5D
   `[num_layers, num_blocks, block_size, num_heads, head_dim]` but the actual
   allocation is per-layer `Array3::zeros((num_blocks, block_size, num_heads *
   head_dim))` (`cache.rs:139-148`) — i.e. `Vec<Array3<f32>>` of shape
   `[blocks, block_size, kv_hidden]` per layer, **host-side ndarray**. The
   bridge must back this with a 4D GPU buffer `[layers, blocks, block_size,
   kv_hidden]` (the layout `execute_paged_attention_v2_native` already
   validates, `lib.rs:2314-2319`). Also: `CacheConfig.num_heads` is populated
   from `ServingConfig.num_kv_heads` (`serving_engine/mod.rs:367`) — it carries
   the KV-head count for GQA models, despite the field name.

The SMALL increment below (gate the prefix-hit prefill-skip behind a
backend-capability flag) is still open and is the recommended next step before
the LARGE bridge — it defuses the latent `step_continuous` + prefix-hit →
wrong-output landmine and makes radix/block state consistent.


- **`RadixCache`** — complete SGLang-style block-aware prefix tree
  (`crates/rullur-executor/src/paged_attention/radix_cache.rs`, 3 passing
  tests). LIVE: `insert_request` on every `add_request_tokens`
  (`serving_engine/lifecycle.rs:68-110`); `extend_cache` after prefill
  (`step_continuous.rs:283-303`); `remove_request` on completion
  (`lifecycle.rs:202`); hit ratio surfaced via `rullur_prefix_cache_hit_ratio`
  gauge (`metrics_registry.rs:232`, `/health`).
- **`BlockAllocator`** + **`PagedKVCache`** — refcounted block sharing
  (`share_blocks`, `fork`), block-paged `[num_layers, num_blocks, block_size,
  num_heads, head_dim]` (`paged_attention/block_manager.rs:80-96,226-246`,
  `paged_attention/cache.rs:53-92`). Prefix-cache-friendly. **Host-side
  ndarray** — not GPU-backed.
- **`ContinuousBatcher` + `ChunkedPrefillScheduler`** — LIVE: schedule a
  `Batch` of up to `max_batch_size` requests
  (`paged_attention/scheduler.rs:182-228`); step loop drains a ready queue
  (`engine/step_loop.rs:40-170`); decode branch builds per-request
  `seq_lens`, `block_tables`, `request_ids` and calls `model.forward` once
  for the whole decode batch (`step_continuous.rs:505-544`).
- **`PagedAttentionV2` CUDA kernel** — built, FFI-wired, native dispatch
  present (`rullur-cuda/src/lib.rs:734-758,1836-1954`,
  `paged_attention.cu:386-830`, accepts `block_tables: &[i32]`). **No graph
  builder emits `MicroOpType::PagedAttentionV2`** → dead in the live path
  (only isolated kernel tests invoke it). Graph builders emit
  `FlashAttention`/`Attention` (`engine/construction.rs:447-451`).

## What's broken / disconnected

- **`SessionBackedModel::forward` ignores `PagedKVCache` and `block_tables`**
  (`crates/rullur-api/src/engine/session_model.rs:593-601,723-731` — both
  params `_`-prefixed/unused). It calls `backend.reset_request_state(
  request_ids.first())` (one slot) and runs `session.run()`, which executes
  `FlashAttention`/`Attention` ops that hit the contiguous `CudaKVCache` path
  (`rullur-cuda/src/lib.rs:1647-1760`) — NOT the paged path. So `PagedKVCache`
  is managed by the radix lifecycle but **never read or written by the model
  forward** on CUDA.
- **`CudaKVCache` is slot-contiguous, single-active** — `[batch, max_seq_len,
  kv_hidden]` per layer (`rullur-cuda/src/kv_cache.rs:75-105`), addressed by a
  single global `current_request_id` (`lib.rs:211,3692,392-401`). The buffer
  is structurally laid out for N requests (per-batch `seq_lens`, free-slot
  pool), but the live call site and the append/decode kernels take **scalar**
  `cache_seq_len`/`kv_seq_len` and offset to one slot
  (`attention_helpers.cu:137-165,251-340`, `lib.rs:1664-1760`).
- **`max_batch_size` clamp** — `model_loader.rs:446-456` and
  `construction.rs:206` clamp the GPU KV cache to `batch=1`, BUT
  `ServingEngine` gets the **unclamped** configured value
  (`construction.rs:294`; default config `max_batch_size=8`). So the batcher
  can schedule up to 8 decode requests while the KV cache has 1 slot.

## Latent decode-corruption landmine (correctness, not just perf)

With the default config (`max_batch_size=8`), if the batcher schedules >1
decode request into one `step()` decode batch, `forward()` calls
`reset_request_state(request_ids.first())` only → request 2..N reuse slot 0
via `current_request_id` → **KV corruption** (or an out-of-slots error from
the 1-slot free pool, `lib.rs:3684-3689`). It is **dormant in practice**
today (the step loop's 1ms sleep + one-request-per-call prefill keep ≤1
request in decode on the test workloads) but it is a real correctness
landmine the moment concurrent decode is exercised. The default
`step_chunked` path also ignores `prefix_len` (zero refs) → no benefit, no
bug. The non-default `step_continuous` path *does* skip prefill on a prefix
hit — with empty GPU KV for the prefix → **wrong outputs** (latent bug,
dormant because `step_continuous` only runs when `chunk_size==0`).

## Enablement plan (ranked)

### SMALL — make metadata consistent + gate the buggy hit path (~1 day)
- Wire `step_chunked` to honor `prefix_len` for scheduling/metadata but
  **gate the prefill-skip behind a backend-capability flag** (CUDA cannot
  hydrate prefix KV yet → don't skip → full prefill, correct but slow).
- Gate `step_continuous`'s hit-skip the same way (kills the wrong-output path).
- Does not yield a CUDA TTFT win yet, but stops the latent correctness bug
  from firing and makes the radix/block state consistent.

### MEDIUM — decode-only static batching on the existing `CudaKVCache` (~1-2 weeks)
The highest-ROI throughput increment without the full paged rewrite. Decode
is the steady-state hot path; today the GPU idles 1ms between single-request
decodes (`step_loop.rs:167`).
1. **Resize GPU KV cache to N** — `model_loader.rs:449`, `construction.rs:206`
   (`min(1)` → `min(N)`). `CudaKVCache` already allocates `[batch, max_seq,
   hidden]` and seeds `free_slots=0..batch` (`lib.rs:535`). VRAM: SmolLM2
   bf16 @ batch=8,seq=2048 ≈ 6 GB on a 4090 — fits.
2. **Per-request slot reset + remove the single global `current_request_id`**
   — `session_model.rs:593-601,723-731`; thread per-request `batch_idx` into
   the attention call site instead of `current_batch_idx()` (`lib.rs:392-401`).
3. **Per-batch `seq_lens` in the append + decode-attention kernels** —
   `attention_helpers.cu:137-165,251-340` + bf16 siblings. Add
   `const int* cache_seq_lens` / `kv_seq_lens` variants; call site
   (`lib.rs:1664-1760`) passes the base pointer + per-batch lengths.
   **Needs a snapshot build to verify (no local nvcc)** + a batched-decode
   correctness test vs a batch=1 reference. Keep the batcher gated to 1 until
   Step 3 lands, then flip.

### LARGE — the keystone: paged-KV bridge (unlocks variable-length batching + zero-copy prefix caching)
- Emit `PagedAttentionV2` in the graph (instead of `FlashAttention`/`Attention`
  for CUDA); consume `block_tables` in `forward()`; back `PagedKVCache` with
  GPU buffers (replace the host-side `Vec<Array3<f32>>` at `cache.rs:59-71`).
  The kernel is already written. This is the structural change that closes
  the gap to vLLM's 203 t/s most decisively (block-level reuse, no padding,
  radix prefix sharing). Separate project from MEDIUM; MEDIUM is the
  pragmatic first increment.

## TTFT attribution

The 61ms vs 13ms SmolLM2 TTFT gap (`KV_CACHE_AND_GRAPH_CAPTURE.md:41`) is
**not instrumented** per-phase. Code attribution points to variable-length
prefill + CUDA-graph-capture-off (kernel-launch overhead) and the
`extract_and_save_kv` host round-trip (`session_model.rs:174-268`) as
plausible hidden costs. A profiling pass (`nsys`/`ncu` around
`session.run()`) is needed to split prefill-compute vs launch vs H2D.

## Reproduction / verification

No cell yet — this is a code-architecture finding from parallel
investigations. The MEDIUM increment should be verified by a batched-decode
cell (concurrent requests, measure throughput vs the batch=1 baseline) on the
LLaMA slice; the LARGE increment by a prefix-cache-hit cell (shared-prefix
workload, measure TTFT vs full-prefill baseline).

## Refs

- `docs/findings/KV_CACHE_AND_GRAPH_CAPTURE.md` (capture bug — same
  variable-prefill class; the input_ids buffer-resize fix is a prerequisite
  for capture and is tracked in `PHI3_INFERENCE_BROKEN.md`).
- `docs/roadmap/swimlanes/SWIMLANE_CUDA_RUNTIME.md:65` ("true continuous
  batching still requires serving-engine + kernel changes").
- Investigations: continuous-batching + prefix-caching sub-agent reports
  (2026-06-18). Key file:line index in those reports.

## Commits

- `9942210` — per-request decode/RoPE launch loops in `rullur-cuda` +
  `set_decode_batch_state` + `prepare_for_decode_batch` (the MEDIUM increment
  plumbing; compiled clean, snapshot build `0eb90d7`/`88e22c6`).
- `de4868c` — resize decode input buffers before `set_input` (the order fix that
  made `9942210` actually run at batch>1; see `DECODE_BATCH_INPUT_IDS_RESIZE.md`).
- MEDIUM increment verified by GPU run `20260622-1851-tl-batch4-reverify`
  (probe PASS 4/4, 0 floods, synthetic 5/5, sharegpt 6/6).
- LARGE paged-KV bridge: no commits yet.

## Cost

_(investigation only — no GPU cell yet; ~4 sub-agent reads, $0.)_