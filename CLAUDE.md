# CLAUDE.md — Rullur

Rullur is a 16-crate Rust + CUDA LLM-inference engine (decomposers, a graph
executor, a compiler pass set, and CPU/CUDA/ROCm/Metal/Vulkan backends). This
file is the project guide for any agent or subagent working in the repo.

## Roadmap — what to trust and what to ignore

- **Start here for the big picture:** `docs/STATE_OF_THE_PROJECT.md` — the
  honest, evidence-grounded map (what's verified, the perf arc, the vLLM gap,
  v1 gate status, honest divergences). Reconciled against the GPU runs, not the
  optimistic framing. Its companion `docs/findings/FAILURE_CATALOG.md` is the
  reusable engineering-lessons catalog (every real bug + its transferable lesson).
- **Active source of truth:** `docs/roadmap/PRODUCTION_PLAN_SINGLE_NODE_CUDA.md`
  (12-week, E0–E7) + `docs/roadmap/PRODUCTION_STATUS.md` (living weekly status)
  + the per-lane `docs/roadmap/swimlanes/*.md`.
- **Ground-truth status:** `docs/findings/*.md` — one file per issue/cell, written
  from real vast.ai / GPU runs. Treat these as the honest record.
- **Release gate:** `docs/roadmap/swimlanes/RELEASE_CHECKLIST.md` (G1–G7) is the
  v1 sign-off checklist.
- **Legacy / overstated — do NOT trust their completion claims:**
  `docs/roadmap/ROADMAP.md`, `docs/roadmap/ROADMAP_INTEGRATED.md`,
  `docs/roadmap/PHASE_1_2_COMPLETE.md`. The "32 architectures,
  Production Ready, 287+ tests" framing overstates reality. Only **LLaMA-family**
  is verified end-to-end on CUDA today (TinyLlama-1.1B, SmolLM2-1.7B on 4090,
  per binary `0c574cc` 2026-06-12; **re-verified on HEAD `d09e520`** by run
  `20260618-1318-tl-inputids-verify` — TinyLlama synthetic 5/5, TTFT p50 78 ms).
  The universal input_ids prefill ordering bug (`SessionBackedModel::forward`
  copied inputs before `prepare_for_prefill` grew the 4-byte decode buffer →
  `Host copy size mismatch: N != 4` for any prefill > 1 token, all
  architectures) is **fixed by `d09e520`** (reorder: `prepare_for_prefill`
  before `set_input`) and verified on LLaMA (TinyLlama synthetic 5/5). **Phi-3
  now SERVES end-to-end on CUDA — verified by run
  `20260618-2100-phi3-vocabfix-verify` on `bfb0555` (4090): synthetic 5/5, 0
  request errors, 13952 input tokens, 599 output tokens, TTFT p50 277 ms, TPOT
  p50 24.6 ms, zero reshape errors.** The Phi-3 blocker was a `vocab_size`
  mismatch (Closed by `bfb0555`): `SessionBackedModel.vocab_size` was sourced
  from `tokenizer.get_vocab_size(true)` (~32011 for Phi-3), but the graph's
  lm_head output has `metadata.vocab_size = 32064` (Phi-3 pads the lm_head above
  the tokenizer vocab), so every decode reshape failed with `incompatible
  shapes`. Fix: `Engine::infer_vocab_size` sources the reshape/sampling vocab
  from the graph output tensor's trailing dim (see
  `docs/findings/PHI3_INFERENCE_BROKEN.md` #4). The earlier "Phi-3 hangs in
  load/serve" framing was a **mis-attribution** — the 1348/verify2 cells wedged
  in vast.ai Bootstrap tar-extraction on bad instances; verify3 ran its bench
  with reshape errors but lost its log on TaskStop-before-cleanup. The
  head_dim-96 flash kernel ran the full Phi-3 bench without crashing (no-crash
  confirmed), but **correctness vs HF logits is still unverified** (#2,
  demoted). The `KV_CACHE_OUT_OF_SLOTS_LOG_FLOOD.md` finding — a 197 MB /
  682 K ERROR-line log flood from the batch=1 KV cache over-scheduling
  concurrent bench requests every step (root cause: `ChunkedPrefillScheduler`
  had no request-count cap; non-fatal, pre-existing, orthogonal to the vocab
  fix) — is **Closed by `3beec3f`**, verified GPU (run
  `20260618-2345-tl-slotsfix-verify`: flood 682K→0, synthetic 5/5 + sharegpt
  6/6). **Qwen2.5-0.5B now LOADS + SERVES on CUDA** (3rd family at the loader)
  — the old "Gemma/Qwen blocked at the loader (no codepath wired)" claim was
  **stale doc drift**: the loader always dispatched Qwen and qwen_model.rs /
  qwen.rs / qwen_loader.rs are real implementations, just not correct for the
  real checkpoint. 3 load/serve blockers fixed by `428ac99` (q/k/v bias loaded
  via a checkpoint probe → `ModelMetadata::has_attention_bias`; `BiasAdd`
  emitted in the decomposer; tied `lm_head` handled like Gemma), GPU-verified
  by run `20260625-1558-qwen25-serve-verify` (4090: 290/290 weights, synthetic
  5/5 + sharegpt 6/6, 0 errors, TTFT p50 75.5 ms). **Qwen correctness is NOT
  yet verified** — that cell's correctness eval was garbage (`numel LTR`
  repetition) due to a **4th blocker**: the chat-template detector had no `qwen`
  arm → `/v1/chat/completions` fell back to LLaMA-2 `[INST]` framing for a
  ChatML model (fixed by `b849e26`, + `scripts/probe_raw_greedy.py`, a raw
  `/v1/completions` no-chat-template probe). **The re-verify cell ran
  (`20260626-1350-qwen25-reverify`, binary `45dea4d`) and Qwen is NOT correct:
  the raw-greedy probe (no chat template) is ALSO degenerate (`:numel:numel…`
  for "The capital of France is"), so the garbage is a FORWARD-NUMERICS bug, not
  the chat template.** Qwen **serves but is numerically wrong** — load/serve +
  chat-template are CLOSED, forward correctness is OPEN. Leading hypothesis
  (code-confirmed, GPU A/B pending): the GEMM `trans_b` convention — Qwen
  declares projection weights `[in,out]`+`trans_b:false` (`qwen_model.rs:170`,
  `qwen.rs`) vs LLaMA's HF-correct `[out,in]`+`trans_b:true`
  (`llama_model.rs:598`); HF ships `[out,in]`, so Qwen loads transposed bytes
  (the byte-count check can't catch a transpose). **This is the same trap as
  `PHI3_GEMM_TRANSPOSE_CONVENTION.md`, so Phi-3's coherent-but-HF-unverified
  output is now suspect too** (raw-greedy-probe it). See
  `docs/findings/QWEN_FORWARD_NUMERICS.md` + `QWEN_SERVING_BLOCKERS.md` +
  DECISIONS D031/D032. Gemma is still blocked at the loader.
  `docs/CURRENT_STATUS.md` was removed as stale.

## Findings must reflect HEAD

If you resolve a finding, mark it **Closed by `<sha>`** in the *same change* and
fix any line references it cites. If you open one, file
`docs/findings/<slug>.md` and link it from a progress run file's `finding_refs`.
The June-2026 sprint drifted findings from code (PHI3 still "Open" after its fix;
graph finding contradicting `construction.rs`) — that drift is the failure mode
this rule prevents.

## Progress logs — synced with vast.ai / GPU runs

Every GPU run and every meaningful reconciliation becomes a structured entry.

1. Copy `docs/progress/runs/_TEMPLATE.md` to
   `docs/progress/runs/<run-id>.md` (`run-id` = `YYYYMMDD-HHMM-<model>-<tag>`,
   e.g. `20260617-1430-tinyllama-graph-verify`). Fill the frontmatter + body from
   the cell's stdout / results.
2. Run `python3 scripts/progress_index.py` to regenerate
   `docs/progress/INDEX.md`.
3. For cross-cutting decisions (not tied to one run), append a block to
   `docs/progress/DECISIONS.md` (append-only — never edit prior blocks).

Run files are the **source of truth**; `INDEX.md` is **generated** — never
hand-edit it. The frontmatter schema is defined in `_TEMPLATE.md`.

## Concurrency rules (multiple subagents may write at once)

- **Write only your own `runs/<run-id>.md`.** Never edit another agent's run file.
- **Never edit `INDEX.md`** — regenerate it with `progress_index.py`.
- **Unique, timestamp-anchored run-ids** make git merges trivial even if two
  subagents race. If you need a tiebreaker, add a suffix (`-a`, `-b`).
- Findings files: append-only edits, one agent at a time per file.

## Known invariants / gotchas (code)

- **Live weight dispatch is `load_weights_for_metadata`** at
  `crates/rullur-api/src/model_loader.rs` (called from the loader's Step 6). It
  dispatches per-architecture. There is **no** Llama-only
  `load_weights_into_session` (removed — it was dead and misled the findings log).
- **`load_phi_weights`** splits Phi-3 fused `qkv_proj` / `gate_up_proj` at load
  time (commit `947eab1`) to reconcile the 291 graph tensor IDs with the 195
  on-disk names. Its `ELEM_BYTES = 4` is safe **only** because
  `ModelWeights::from_safetensors` forces F32 (`weight_loader.rs::convert_to_f32`).
  If bf16/fp16 weight loading is ever wired, this becomes a silent landmine — add
  a dtype assert.
- **The reshape/sampling `vocab_size` MUST be sourced from the graph, not the
  tokenizer** (`Engine::infer_vocab_size`, `crates/rullur-api/src/engine/construction.rs`,
  commit `bfb0555`). `SessionBackedModel::forward` reshapes the decode output as
  `Array2::from_shape_vec((1, vocab_size), output)`, and the output is the lm_head
  logits `[batch, seq, metadata.vocab_size]`. Models like Phi-3 **pad the lm_head
  above the tokenizer's reported vocab** (config 32064 vs tokenizer ~32011; the
  trailing ids are reserved/unused), so `tokenizer.get_vocab_size(true)` ≠ the
  graph output dim → `incompatible shapes` on every decode step. LLaMA-family
  only worked because its tokenizer size == config size (no gap) — the bug was
  latent there. Do NOT revert `vocab_size` to the tokenizer value. The
  `id_to_token` table (`tokenization.rs`) over `0..vocab_size` handles gap ids via
  `<unk:N>` — no crash. See `docs/findings/PHI3_INFERENCE_BROKEN.md` #4.
- **Batch=1 serving used to reject concurrent requests every step at ERROR
  level** — a non-fatal but 197 MB / 682 K-line log flood (`CUDA KV cache out
  of slots`). Root cause was a **scheduler over-scheduling bug**, not noisy
  logging: `ChunkedPrefillScheduler` (the hot path when `chunk_size > 0`, the
  default) had no request-count cap, so it packed all active decode requests
  into one batch while the KV cache had 1 slot; the `min(max_batch_size,
  gpu_max_batch)` clamp reached `ContinuousBatcher` but **not**
  `ChunkedPrefillScheduler`. **Fixed by `3beec3f`** — `ChunkConfig.max_batch_size`
  is threaded into `ChunkedPrefillScheduler` and `schedule()` breaks when
  `batch.len() >= max_batch_size`, so under `gpu_max_batch=1` the batch holds
  one request and the "out of slots" error cannot fire. **Verified GPU** (run
  `20260618-2345-tl-slotsfix-verify`, TinyLlama, `85e5d2e`/`3beec3f`):
  `grep -c "out of slots"` 682,541→0; onstart.log 197 MB/682K lines→45 KB/492
  lines; synthetic 5/5 + sharegpt 6/6, 0 errors (the cap also cleared the
  sharegpt empty-string issue). The same verify run surfaced a P3 —
  `CHUNKED_COMPLETE_HITS_UNDRIVEN_BATCHER.md` (19 one-shot `RequestId(N) not
  found` ERROR lines at teardown, pre-existing noise the flood had buried) —
  **Closed by `3d611b5`** (verified GPU run
  `20260623-0330-tl-p3-teardown-verify`: `RequestId ... not found` 5-19→0, 0
  `ERROR rullur`, synthetic 5/5 + sharegpt 6/6). The fix guards the three
  unconditional `self.batcher.*` call sites in
  `rullur-executor/src/serving_engine/lifecycle.rs` behind
  `chunked_scheduler.is_none()` (the chunked path routes exclusively through
  the chunked scheduler; the continuous batcher is never driven when the
  chunked scheduler is active, so its `complete_request`/`abort_request`/`add_request`
  were missing on the chunked path). See
  `docs/findings/KV_CACHE_OUT_OF_SLOTS_LOG_FLOOD.md`.
- **CUDA graph capture** ships **OFF by default** — the bare-default
  `auto_on` gate in `crates/rullur-api/src/engine/construction.rs` is a
  `sm_version() >= 999` sentinel (never true), so a bare `rullur serve` never
  auto-enables capture. Override with `RULLUR_FORCE_CUDA_GRAPH=1` (force on,
  operator experiment) / `RULLUR_DISABLE_CUDA_GRAPH=1` (force off; the
  `run_cell.py` default). Capture is broken on sm_86 *and* sm_89
  (variable-prefill-len buffer-resize collision — the captured decode graph
  bakes a static 1-token `input_ids` buffer); `63768cc` did NOT fix it
  (re-verified on a 4090, `20260617-2313-tl-graphverify`, DECISIONS D006).
  The static-input_ids half of that bug class (copy before
  `prepare_for_prefill` grew the 4-byte decode buffer) is fixed by `d09e520`
  for the capture-OFF serving path (verified LLaMA synthetic 5/5) — but
  CUDA-graph **capture** is still broken (the captured graph bakes the static
  buffer; needs static-shape re-capture per prefill length, out of v1 scope).
  See `docs/findings/PHI3_INFERENCE_BROKEN.md` + `KV_CACHE_AND_GRAPH_CAPTURE.md`.
- **GPU KV cache is single-active-request by default:** a `gpu_max_batch` knob
  (RuntimeConfig, serde default 1, landed `681a95d` / D011 step 1+2) gates both
  KV-cache allocation and the continuous batcher (`min(max_batch_size,
  gpu_max_batch)`). With the default 1 this is identical to the old
  `max_batch_size`-clamped-to-1 behavior, AND it closes the latent
  decode-corruption landmine where the batcher could schedule >1 decode
  requests into a 1-slot KV cache. The single global `current_request_id` is
  gone (replaced by `active_batch_idx`). **Both schedulers now respect the
  clamp** — `ContinuousBatcher` since `681a95d`, `ChunkedPrefillScheduler`
  (the actual hot path under the default `chunk_size: 512`) since `3beec3f`,
  which added `ChunkConfig.max_batch_size` + `schedule()` guards (the chunked
  path was previously unclamped — the `3beec3f` log-flood fix). **D011 step 3
  (MEDIUM) landed: batch>1 decode is now CORRECT** (`9942210` per-request
  decode/RoPE launch loops + `set_decode_batch_state` + `prepare_for_decode_batch`,
  + `de4868c` resize-before-`set_input` order fix — the `d09e520` set-input-
  before-resize bug class completed for the decode batch dimension; see
  `docs/findings/DECODE_BATCH_INPUT_IDS_RESIZE.md`). Verified GPU run
  `20260622-1851-tl-batch4-reverify` (TinyLlama, 4090, `gpu_max_batch=4`,
  binary `rullur-cuda-release-88e22c6`): `verify_batched_decode.py` probe
  **PASS 4/4** (token-identical sequential batch=1 vs concurrent batch=4),
  `Host copy size mismatch` 543,559→0, `out of slots` 0, synthetic 5/5 +
  sharegpt 6/6 (was 2/6 broken pre-fix), and batch=4 beat batch=1 (synthetic
  TTFT 61.9 vs 85.7 ms, +19% aggregate throughput). The `gpu_max_batch` default
  stays 1 — flipping it is a separate operator decision now that batch>1 decode
  is correct. **D030 (2026-06-25) now provides the throughput DATA for that
  decision: a dense concurrent-decode probe (`probe_concurrent_throughput.py`,
  run `20260625-144719-tl-batch1-thruput`, binary `b6039a7`, paged+buffer-pool,
  `gpu_max_batch=4`, fuses OFF) measured batch=4 = **×3.17 aggregate throughput**
  (505.2 vs 159.3 tok/s) — batch>1 is a REALIZED win, decisively superseding
  D024's pre-pool "no-win" (which was confounded by the host-resize overhead
  D027 fixed). The paged kernel scales near-linearly to batch=4 (~1.2× batch=1
  kernel for 4× the work → GEMM-bound, fills the 128 SMs). The default
  synthetic/sharegpt bench only sustains batch=1/2 → under-reports batch>1
  throughput by ~3×; `probe_concurrent_throughput.py` (wired into
  `vast_test_payload.sh` after the identity probe) is the batch>1 throughput
  gate. See DECISIONS D030. The absolute TPOT gap vs vLLM remains (~3× slower
  per-token: rullur 159 tok/s batch=1 vs vLLM ~500) — a KERNEL-EFFICIENCY gap
  (the ~400 small memory-bound GEMV kernels, ~5.5 ms, D028), NOT launch overhead
  (D028: ~0) and NOT fuses (D029: ≤3%); the long-term lever is deep kernel
  fusion (QKV+RoPE+attn in one kernel, like vLLM's) + the varlen kernel (D023).** The approach is decode-only static batching on the flat
  `CudaKVCache` (zero CUDA kernel-signature changes; per-request launch loop
  with `batch_size=1`); the LARGE paged-KV bridge (4D `[layers, blocks,
  block_size, hidden]` layout + `PagedAttentionV2` + zero-copy prefix caching)
  remains Open as the next throughput increment toward vLLM parity — it
  unlocks variable-length batching (no padding), not needed for static
  decode batching. See `docs/findings/PAGED_KV_EXECUTION_DISCONNECT.md` +
  `KV_CACHE_OUT_OF_SLOTS_LOG_FLOOD.md`.
- **bf16 KV cache is decode-only** (`64be6ff`+`6caef29`); prefill still uses the
  F32 scratch path.
- **Fused-proj QKV is wired into the LLaMA path, env-gated OFF by default**
  (`RULLUR_FUSED_QKV=1` to enable; commit `e80c7e3`; mirrors the
  `RULLUR_FORCE_CUDA_GRAPH` / `RULLUR_DISABLE_CUDA_GRAPH` precedent). When set,
  the decomposer `decompose_attention_fused` emits one fused GEMM
  `Gemm(input, qkv_weight, trans_b=true -> [m, q_dim+k_dim+v_dim])` + a
  `FusedQKVProj` split (CUDA `split_qkv_kernel_fp32` / `FusedQkvProjection::split_qkv`)
  instead of 3 separate Q/K/V GEMMs (~44 fewer launches/step on TinyLlama's 22
  layers); RoPE/FlashAttention unchanged. The loader `load_llama_fused_weights`
  arm row-concatenates the 3 on-disk q/k/v weights (Q rows, then K rows, then V
  rows — pure byte concat) into the fused `qkv_weight`; GQA-aware
  (q_dim=num_heads*head_dim, k_dim=v_dim=num_kv_heads*head_dim). The **default
  unfused path stays byte-identical** (parallel `qkv_weights:
  Vec<Option<TensorId>>`; `[1]`-dummy q/k/v when fused to avoid VRAM waste).
  **Verified GPU** (run `20260623-0012-tl-fusedqkv-ab`, TinyLlama, 4090,
  `e80c7e3`): same-instance A/B (server started twice, flag on then off, same
  weights, greedy text diffed) verdict **AMBIG_fpnoise_shared_prefix** — 4/5
  byte-identical, the 5th shares a 188-char common prefix, **0 diverge-from-
  char-0** (rules out a Q/K/V wiring/GQA bug). The non-identical prompts are
  **FP-noise**, not a bug: the fused GEMM (one launch, n=q_dim+k_dim+v_dim) tiles
  differently than the 3 separate Q/K/V GEMMs → different FP accumulation order →
  bit-different logits → near-tie argmax flips on some prompts. Correct but
  not byte-identical — acceptable for an env-gated experiment. The `gpu_max_batch`
  cap (`3beec3f`) and capture-OFF path apply unchanged. F32/F16 only; BF16 errors
  (kernel constraint). The default stays OFF; flipping it is a separate operator
  decision (exactly like `gpu_max_batch`). See
  `docs/findings/FUSED_QKV_PROJ_WIREUP.md` + DECISIONS D018. Follow-ons (Open):
  Phi-3 fused path is **NOT a trivial verbatim fill** — Phi uses `trans_b:false`
  for ALL 7 GEMMs (`phi.rs:57,77,95,150,188,206,235`) vs LLaMA's `trans_b:true`,
  so a verbatim-fill fused arm would diverge from char 0; it needs a load-time
  transpose of `qkv_proj` (option 1, keeps Phi's convention) OR a Phi-wide switch
  to `trans_b:true` + HF re-verify (option 2, the #2 effort) — see
  `docs/findings/PHI3_GEMM_TRANSPOSE_CONVENTION.md`. The MLP `gate_up_proj`
  fuse follow-on is **Closed** (`feae70d`, env-gated `RULLUR_FUSED_MLP=1` — see
  the bullet below). Full fused GEMM+split in one kernel
  (`FusedQkvProjection::forward_full`) remains Open.
- **Fused MLP `gate_up_proj` is wired into the LLaMA path, env-gated OFF by
  default** (`RULLUR_FUSED_MLP=1` to enable; commit `feae70d`; a **separate**
  flag from `RULLUR_FUSED_QKV`; all four `RULLUR_FUSED_QKV × RULLUR_FUSED_MLP`
  combos are valid + unit-tested — 201/157/179/135 weights; 201 = neither
  fused, 157 = qkv only (−44), 179 = mlp only (−22), 135 = both (−44−22)). When set, the
  decomposer `decompose_transformer_layer_with_fuses` emits one fused GEMM
  `Gemm(input, gate_up_weight, trans_b=true -> [m, 2*intermediate])` + a
  `FusedGateUpProj` split (new CUDA `split_gate_up_kernel_fp32`/`_fp16` /
  `FusedMlpProjection::split_gate_up`) instead of 2 separate gate/up GEMMs
  (~44 fewer launches/step on TinyLlama's 22 layers); SwiGLU + down_proj
  unchanged. This was **Tier 2** — a new kernel was required (unlike QKV which
  reused `split_qkv`): no `FusedGateUpProj` op / gate_up split kernel existed on
  the GPU path. The loader `LlamaFusedSrc::GateUpConcat` arm byte row-stacks
  the on-disk gate then up weights (pure byte concat) into the fused
  `gate_up_weight [2*intermediate, hidden]`. Math: `trans_b:true` →
  `result[:,0:intermediate] = input @ gate_weight^T`, `result[:,
  intermediate:] = input @ up_weight^T` (identical to the 2 unfused GEMMs).
  The **default unfused path stays byte-identical** (parallel
  `gate_up_weight: Option<TensorId>`; `[1]`-dummy gate/up when fused to avoid
  VRAM waste; the shared `decompose_transformer_layer` used by ~20 external
  decomposers + `decompose_attention_fused` kept intact). **Verified GPU**
  (run `20260623-0230-tl-fusedmlp-ab`, TinyLlama, 4090, `feae70d`/`717fc3f`):
  same-instance A/B verdict **PASS** — **5/5 byte-identical, 0 diverge-from-
  char-0** — **cleaner than the QKV A/B** (the MLP 2-way equal split produced no
  FP-noise divergence on these prompts, vs QKV's 1/5 flip). Loader loaded 179
  fused weights (`fused_qkv=false, fused_mlp=true`) vs 201 control; 0 reshape,
  0 `out of slots`; the 5 `RequestId not found` lines in both = the known P3
  `CHUNKED_COMPLETE_HITS_UNDRIVEN_BATCHER` teardown noise, not a regression.
  F32/F16 only; BF16 errors (kernel constraint). The default stays OFF;
  flipping it is a separate operator decision (exactly like
  `RULLUR_FUSED_QKV` / `gpu_max_batch`). See
  `docs/findings/FUSED_MLP_GATE_UP_WIREUP.md` + DECISIONS D019. Follow-ons
  (Open): a Phi-3 MLP fuse hits the same `trans_b:false` convention blocker
  (see `PHI3_GEMM_TRANSPOSE_CONVENTION.md`); a native CUDA arm for the generic
  `Split` op is a separate perf project (today `Split` has no CUDA dispatch
  arm, so it **falls back to the CPU bridge** on GPU — correct but slow, not
  broken; mamba/dbrx/mpt/starcoder use it); full fused GEMM+split in one kernel
  (MLP analogue of `FusedQkvProjection::forward_full`).
- **Device-buffer free-list pool is wired into the CUDA path, env-gated OFF by
  default** (`RULLUR_BUFFER_POOL=1` to enable; commit `eb7e2ab`; a **separate**
  flag from the fuses/`RULLUR_PAGED_KV`). When set, `CudaBackend::allocate_buffer`
  reuses a freed same-size buffer from `free_pool` (no `cudaMalloc`, no zeroing
  H2D copy) and `free_buffer` returns it to the pool (no `cudaFree`) —
  eliminating the per-step `prepare_for_decode_batch` grow/shrink cost at batch>1
  (the D026 host-path culprit: `host_us` 57us@batch1 vs ~5ms@batch2, scaling
  linearly with batch — the direct mechanism for the old "batch>1 ≈ batch=1"
  zero-throughput-gain). The default OFF path stays byte-identical (fresh
  `cudaMalloc`+zero on allocate, `cudaFree` on free). Correctness-preserving
  because the resized buffers are transient activations always overwritten
  before read; persistent buffers (4D paged KV cache) are 4D-shaped → never
  match a resize arm → allocated once at init (pool miss → zeroed). **Verified
  GPU** (run `20260625-1245-tl-bufpool-perf`, TinyLlama, 4090, `eb7e2ab`):
  same-instance PROF_DECODE batch=2 `host_us` 5025→225us (**22× drop**),
  `prepare_us` ~5000→201us (~25× drop), batch>1 now 1.76× cheaper per token
  than batch=1 (was zero gain), sharegpt **+61%** aggregate throughput
  (86.4→139.0 t/s; synthetic parity 132.5 vs 131.2 — batch=1-dominated), probe
  PASS 4/4 byte-identical, 0 regressions. `launch_us` now dominates (>95%) —
  the next decode-TPOT keystone is the ~400-launches/step at capture-OFF
  (CUDA-graph capture, broken on sm_89). The default stays OFF; flipping it is a
  separate operator decision (exactly like `RULLUR_PAGED_KV`/`gpu_max_batch`).
  See `docs/findings/DECODE_BATCH_BUFFER_REALLOC.md` + DECISIONS D027.
- **Decode TPOT is GPU-kernel-bound, NOT launch-bound** (D028, `b6039a7`,
  verified GPU run `20260625-1339-tl-profdecode-gpu`, TinyLlama 4090). D027's
  "`launch_us` dominates" was confounded — `run_with_graph` is synchronous
  (`executor.execute` syncs at executor.rs:143), so the prior `kernel_us` was 0
  (a no-op `synchronize()`). `7a9e542`+`b6039a7` added a CUDA-event pair around
  `run_with_graph` in `forward_decode` (`RULLUR_PROFILE_DECODE=1`, default off,
  byte-identical): `cudaEventElapsedTime` = true GPU kernel time (`kernel_us`),
  `launch_overhead_us = launch_us − kernel_us`. Result (p50): batch=1
  `launch_us`=5514us, `kernel_us`=5520us, **`launch_overhead_us`=0**; batch=2
  launch=6055us, kernel=6060us, overhead=0. **The GPU is busy essentially the
  entire `launch_us`** — the ~5.5ms/forward is ~400 small memory-bound GEMV
  kernels (batch=1, seq=1); host launch overhead is fully hidden behind GPU
  work (the host issues launches while the GPU runs the previous ones — the GPU
  never starves). **This REFUTES the D027 hypothesis that CUDA-graph capture is
  the decode-TPOT lever** (capture collapses launch overhead, which is already
  ~0) — do NOT scope a capture fix for sm_89 on decode-TPOT grounds. The real
  lever is **kernel-time reduction**: fuses (`RULLUR_FUSED_QKV`/`RULLUR_MLP` —
  memory-traffic reduction at batch=1, NOT launch-count reduction) and batch>1
  (GEMV→GEMM). TPOT p50 6.9ms = kernel ~5.5ms (80%) + ~1.4ms per-step
  host/scheduling. Two fixes were needed to make the event split work: `cd89d54`
  (E0716 — bind `backend` to a `let` before downcast) and `b6039a7`
  (`cudaEventSynchronize(end)` before `cudaEventElapsedTime` — the `end` event
  recorded after `run_with_graph` was still PENDING → `cudaErrorNotReady`
  silently → 0 via `unwrap_or`). See `docs/findings/PAGED_DECODE_KERNEL_IS_BATCHED.
  md` step 4 (Closed) + DECISIONS D028 + run `20260625-1339-tl-profdecode-gpu`.
  **The fuse A/B named here is now run + CLOSED (D029, run
  `20260625-142750-tl-fuseddecode-ab`, binary `b6039a7`, fuses ON vs the D028
  fuse-OFF baseline, same binary+config): `kernel_us` p50 dropped only −2.9%
  (batch=1) / −0.9% (batch=2) — below the 10% GO threshold, within cross-instance
  noise; `launch_overhead_us` stayed ~0 with fuses ON (the ~88 fewer
  launches/step are irrelevant — D028's "launch overhead hidden" holds). The
  input-read saving is ~0.06% of QKV weight traffic (negligible); the only real
  lever was K/V GEMV occupancy (unfused K/V are 2048×512, low occupancy), which
  is marginal. **Fuses are NOT a meaningful decode-TPOT win; the fuse default
  stays OFF for throughput.** The `FusedQkvProjection::forward_full` Open item is
  downgraded (saves ~0 launch overhead + ~0.06% input-read → marginal, NOT a
  priority). The remaining decode-TPOT levers are batch>1 (GEMV→GEMM, D027 showed
  1.76× cheaper per token post-pool) and kernel-level persistent/fused-kernel work
  (collapse the ~400 small memory-bound GEMV kernels into fewer larger ones).
  See DECISIONS D029.
- **Paged-KV bridge is wired into the CUDA path, env-gated OFF by default**
  (`RULLUR_PAGED_KV=1` to enable; a **separate** flag from `RULLUR_FUSED_QKV`/
  `RULLUR_FUSED_MLP`). When set, the decomposer emits `PagedAttentionV2` (one
  attention op per layer) + 4 new graph tensors (`k_cache_4d` + `v_cache_4d`
  4D `[layers, blocks, block_size, num_kv_heads*head_dim]` F32 persistent,
  `block_tables` `[batch, max_blocks]` U32, `seq_lens` `[batch]` U32) and
  `execute_paged_attention_v2_native` branches internally on `seq_len` (hybrid
  Option A): prefill (`seq_len>1`) scatters K/V into the 4D cache via the new
  `paged_kv_cache_scatter_fp32` kernel + runs the proven causal flash kernel
  (`launch_flattened_attention_gqa_fp32`) over the transient; decode (`seq_len
  ==1`) scatters 1 token + runs `paged_attention_v2_fp32` over the 4D cache.
  `gpu_max_batch=1` for the first slice. The **default unpaged path stays
  byte-identical** (`paged_kv_enabled()` false → HEAD emits `FlashAttention`;
  unit-tested). **Verified GPU** (runs
  `20260623-2345-tl-pagedkv-fixverify` A/B + `20260623-2321-tl-pagedkv-regression`,
  TinyLlama, 4090, binary `rullur-cuda-release-89ea2e8`): A/B verdict
  **AMBIG_fpnoise_shared_prefix**, `n_diverge_from_char0=0` (no prefill
  divergence → no wiring bug), per-prompt paged-ON output is varied (not a stuck
  token — the degenerate `"IN IN IN"` output from the prior `20260623-2144`
  run is GONE); regression synthetic `requests_ok=5/5` + sharegpt `6/6`, 0
  errors, 0 `out of slots`, 0 reshape, 0 `RequestId not found` (P3 stays
  closed), inferred config correct (22 layers, 32 heads, 4 kv_heads, head_dim=
  64). The numerics root cause was a **missing-warp-max-broadcast** in
  `paged_attention_v2_kernel` + `paged_attention_v2_split_kv_kernel` (after the
  Phase-1 `__shfl_down_sync` reduce only lane 0 held the true max; Phase 2 ran
  `expf(qk - local_max)` on every lane with partial maxes → over-counted exp →
  corrupted softmax; context ≤8 tokens accidentally correct, >8 degenerate) —
  fixed by `6e44f4e` (`local_max = __shfl_sync(0xffffffff, local_max, 0)` after
  each warp-max reduce in both v2 kernels; V1 kernels were clean via
  shared-memory broadcast). `5296c26` added `PagedAttentionV2` arms to
  `infer_num_layers`/`infer_num_heads`/`infer_num_kv_heads`/`infer_head_dim`
  (the paged path was falling back to hardcoded 32 layers/head_dim=128 instead
  of TinyLlama's 22/64 — wiring hygiene, NOT the numerics cause; CUDA
  `forward()` doesn't read those fields). The bug was found via the user's
  gpuemu GPU-less differential-fuzz oracle (`gpuemu/diff_fuzz_paged.py`,
  `PAGED_KUT_FIXED` toggle reproduces it). The default stays OFF; flipping it is
  a separate operator decision (exactly like the fuses/`gpu_max_batch`). See
  `docs/findings/PAGED_KV_EXECUTION_DISCONNECT.md` (**Closed by `6e44f4e`**) +
  DECISIONS D021. **Paged batch>1 decode is now CORRECT** —
  `docs/findings/PAGED_BATCH_DECODE_CONTAMINATION.md` (**Closed by `68e6e71`**,
  verified GPU run `20260625-0808-tl-paged-batch4-reverify`: probe PASS 4/4,
  0 errors; DECISIONS D022). The contamination root cause was that
  `SessionBackedModel::forward_decode()` — the decode entry the CUDA build
  always routes through (`use_cuda_graphs = is_cuda()`, independent of
  `RULLUR_DISABLE_CUDA_GRAPH`) — lacked the paged upload (`set_input(2)
  block_tables` / `set_input(3) seq_lens`) that `forward()` has, so the
  `PagedAttentionV2` op read stale `block_tables`/`seq_lens` frozen at the
  last prefill upload → garbage → `\nWHERE2.` stuck loop at batch>1. Fix:
  extracted `upload_paged_state(batch, block_tables, seq_lens, total_seq_len)`
  called from **both** `forward()` and `forward_decode()` (no-op when paged
  off → default path byte-identical); temp diagnostics removed (`ed3d2c3`).
  This also fixes batch=1 paged decode — D021's `AMBIG_fpnoise_shared_prefix`
  / `n_same=0/5` verdict was the milder, self-consistent off-by-one form of the
  same bug (frozen seq_lens = own request's prefill value), misread as FP-noise.
  Follow-ons (Open, out of v1 scope): variable-length (no-padding)
  multi-request batching, prefix-cache-hit cell (radix block reuse — scatter
  must not overwrite refcounted shared blocks), FP16/BF16 paged decode, Llama-3
  head_dim=128 ((128,16)/(128,32) template), `use_split_kv` benchmarking, and a
  re-run of `run_paged_kv_ab.py` to confirm batch=1 paged now agrees more
  cleanly with the flat `FlashAttention` path (the D021 reconciliation).
- `rullur-vulkan` is excluded from the Cargo workspace by design (shaderc-sys/ash
  not reconciled) — expected, not a bug.

## Build / test / run

```bash
cargo build --release --workspace                          # vulkan excluded by design
cargo build --release --package rullur-api --features cuda # GPU build
cargo test --workspace                                      # ~50 #[ignore] are GPU-gated — expected to skip w/o HW
cargo clippy --workspace                                    # keep clean

python3 scripts/generate_model_config.py --model-path models/<m> --backend cuda > models/<m>/rullur_config.toml
python3 scripts/progress_index.py                           # regenerate the progress INDEX

# GPU cells (vast.ai) — guardrails: ~$25/run, $100/day, max 2 concurrent, 90-min wall
python3 scripts/run_cell.py --cell-id <id> --hf-name <hf> --tier 4090 --engines rullur ...
# or drive an autonomous loop via the babysit-vast skill
```

## Local model fixtures

`models/{tinyllama, phi3-mini, qwen2.5-0.5b, gemma-2b}/`. `phi3-mini` is sharded
(`model-0000{1,2}-of-00002.safetensors` + `model.safetensors.index.json`) and has
no `rullur_config.toml` yet — generate one with `generate_model_config.py`.