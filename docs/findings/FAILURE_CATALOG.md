# Failure Catalog — engineering lessons from building an LLM inference engine

A curated, reusable catalog of the **real** bugs and mis-attributions hit while
bringing rullur (a Rust + CUDA LLM inference engine) to a working single-node
CUDA serving slice. Each entry is self-contained: symptom → root cause → fix →
**the transferable lesson** → why it was hard to catch.

This is a synthesis of the per-issue records in `docs/findings/*.md`, organized
for **reuse** — onboarding, blog posts, conference talks, "war stories" decks.
The companion [`docs/STATE_OF_THE_PROJECT.md`](../STATE_OF_THE_PROJECT.md) has
the project map; this file is the "what we learned" half.

> **A note on the verification grammar used throughout.** Almost every fix is
> gated on a GPU "cell" (a rented vast.ai run) plus a **same-instance A/B text
> probe** with three verdicts: **PASS** (byte-identical output), **AMBIG /
> FP-noise** (diverges but shares a long common prefix → floating-point
> accumulation-order noise, acceptable), and **FAIL / wiring-suspected**
> (diverges from character 0 → a real permutation/wiring bug). The signal
> **"diverge-from-char-0 = 0"** is load-bearing: it's how you tell FP-noise
> from a correctness bug. That distinction is itself one of the most
> transferable lessons here.

---

## The five meta-lessons (if you read nothing else)

1. **A consistency check between two values derived from the same wrong
   assumption is worthless.** (§2.4: a graph/name count check passed *because*
   both sides were wrong in agreement, silently dropping 72 weight tensors.)
   Validate against ground truth, not against another copy of your assumption.

2. **"Works on the test model" can mean "the test model's shape hid the bug."**
   LLaMA's tokenizer-size == config-size hid a universal vocab bug (§2.1);
   GQA's small KV cache hid a 32× oversizing bug (§2.3); MHA-only kernel strides
   hid a GQA bug (§3.3). The bug was always there; the test model was lucky.

3. **Measure before you scope — and verify your profiler measures what you
   named.** The decode-TPOT arc (§6.2) cycled through four wrong mental models
   (serial loop → host overhead → launch-bound → kernel-bound); two of the
   profilers themselves were silently broken. Only instrumentation closed it.

4. **A log flood / "hang" / scary metric is a *symptom*, not the bug.** A 197 MB
   ERROR flood was a scheduler over-scheduling bug, not a logging problem (§5.1);
   a "25-minute hang" was lost logs + infra stall (§6.1); a "1-second TTFT" was a
   non-streaming routing bug measured as total-time (§6.4). Treating the symptom
   hides the cause.

5. **Dead code is unverified code, and an allocated weight is not a consumed
   weight.** Wiring up "already-written" paged kernels surfaced three latent
   defects (§3.3); a loaded bias tensor sat unread because a stale TODO never got
   rewired (§2.5). "Written" ≠ "correct"; "loaded" ≠ "used."

---

## Theme 1 — Buffer-shape & call-ordering bugs

The single most recurrent bug class: a device buffer is allocated at its
**steady-state (decode) shape**, then the **first (prefill) or wider (batch)**
call needs a bigger buffer — and the copy happens *before* the resize.

### 1.1 The universal `input_ids` prefill ordering bug
*`PHI3_INFERENCE_BROKEN.md` #1 · Closed by `d09e520`*

- **Symptom:** `Host copy size mismatch for BufferId(127): 148 != 4` on every
  step; synthetic 0/5, GPU utilization 0% the whole bench (nothing reached
  compute).
- **Root cause:** `forward()` called `set_input(0, …)` (host→device copy) *before*
  `prepare_for_prefill(seq_len)` (the resize). The `input_ids` buffer is
  allocated at the decode shape `[1,1] U32` = **4 bytes for every model**. Any
  prefill of N>1 tokens copies `N*4` bytes into a 4-byte buffer; a strict
  size-equality check rejects it. Decode worked because 4 == 4.
- **Fix:** Reorder — `prepare_for_prefill` before `set_input`.
- **Lesson:** A buffer sized at its steady-state shape is the *wrong* size on the
  first call. Grow before you copy. And: a **strict size-equality copy check** is
  what turned silent corruption into a loud, catchable error — keep those checks.
- **Why hard:** Only prefill has seq_len>1, so it's invisible to any decode-only
  test; decode's 4==4 made it look architecture-specific until traced to a shared
  allocation shape.

### 1.2 The same bug along the batch axis
*`DECODE_BATCH_INPUT_IDS_RESIZE.md` · Closed by `de4868c`*

- **Symptom:** **543,559 lines / 118 MB** of `Host copy size mismatch: M != 4`
  the instant the scheduler packed >1 decode request. The mismatch sizes decode
  to batch (`8 != 4` = batch 2, `16 != 4` = batch 4).
- **Root cause:** Identical class to 1.1, but the *batch* dimension:
  `prepare_for_decode_batch(batch)` ran *after* `set_input` in the decode branch.
- **Lesson:** When you fix an ordering bug along one axis (sequence length), the
  **same bug exists along every other axis that resizes the same buffer** (batch).
  The fix isn't done until you audit all dimensions.
- **Why hard:** `gpu_max_batch` defaulted to 1, so the batcher never packed >1
  decode request — the batch path was simply never exercised.

### 1.3 A captured CUDA graph bakes a static buffer shape
*`KV_CACHE_AND_GRAPH_CAPTURE.md` · Open (capture ships OFF)*

- **Symptom:** With graph capture forced on: `Host copy size mismatch
  BufferId(506): 44 != 4` + `operation failed due to a previous error during
  capture`; server dead before the first response.
- **Root cause:** Same static-1-token-`input_ids` root, but structural — a
  **captured CUDA graph bakes in the buffer shape at capture time** (1-token
  decode), so it cannot replay a variable-length prefill. An attempted
  "invalidate graph cache on resize" fix did **not** close it: the problem isn't
  a stale cache entry, it's that the captured artifact is shape-frozen.
- **Lesson:** CUDA graph capture trades flexibility for launch-overhead
  collapse — anything variable-length cannot go through a graph captured at a
  fixed shape. Cache-invalidation doesn't help a shape-frozen artifact; you need
  per-shape re-capture.
- **Why hard / mis-attributed:** Believed to be sm_86-specific; re-verifying on
  sm_89 proved it architecture-independent. **Two separate findings independently
  mis-scoped it as hardware-specific.** (And per §6.2, capture wouldn't even help
  decode TPOT — launch overhead is already ~0.)

### 1.4 Intermittent first-decode fault on sm_86
*`SM86_FIRST_DECODE_FLAKY.md` · Open (doesn't block sm_89+)*

- **Symptom:** On a 3060, the first request either succeeds or dies with `CUDA
  stream synchronization failed` then thousands of `cudaMemcpy failed` until
  SIGTERM — **non-deterministic across instances**, same binary.
- **Root cause:** Unresolved. The *first* `Decode run failed` is the real fault
  (a sync-time error → the kernel already launched and faulted); every later
  `cudaMemcpy failed` is the **poisoned CUDA context** refusing work. Suspected:
  an Ada (sm_89) instruction in the multi-arch fatbin that JITs illegally on
  sm_86 from a cold context.
- **Lesson:** `"stream synchronization failed"` is a **deferred** error — the
  kernel already ran and faulted at sync, *not* a launch-config error; once it
  fires, the whole context is poisoned and every later op is secondary noise.
  Debug the *first* error, ignore the cascade. A multi-arch fatbin can JIT
  instructions illegal on a lower SM.
- **Why hard:** Intermittent, context-state-dependent, and the root error is
  buried under thousands of cascade lines.

---

## Theme 2 — Silent-wrong-math (vocab / config / dropped weights)

The most dangerous class: **no crash, plausible-but-wrong output.**

### 2.1 Tokenizer vocab ≠ padded lm_head vocab
*`PHI3_INFERENCE_BROKEN.md` #4 · Closed by `bfb0555`*

- **Symptom:** Every step: `Failed to reshape output: incompatible shapes`
  (32064 ≠ 32014).
- **Root cause:** The decode output was reshaped to `(1, self.vocab_size)` where
  `vocab_size` came from `tokenizer.get_vocab_size()` (~32014), but the graph's
  lm_head output is sized by `config.json` (`32064`). **Phi-3 pads its lm_head
  above the tokenizer vocab** (ids 32015–32063 reserved/unused). 32064 floats
  came back into a 32014-wide reshape.
- **Fix:** Source the reshape/sampling vocab from the **graph** output tensor's
  trailing dim (`Engine::infer_vocab_size`), never from the tokenizer.
- **Lesson:** **Tokenizer vocab ≠ graph/lm_head vocab** whenever a model pads its
  lm_head above the reported tokenizer size. Derive output dims from the graph.
- **Why hard:** **LLaMA never tripped it** — its tokenizer size *equals* its
  config size (32000 == 32000) — so it shipped "verified on LLaMA" while silently
  broken for any padded model. Also initially masked as a *downstream cascade* of
  the §1.1 set_input failure, so it couldn't be seen as independent until prefill
  got past the copy.

### 2.2 On-disk fused weights vs split graph topology
*`PHI3_WEIGHT_COUNT_MISMATCH.md` · Closed by `947eab1`*

- **Symptom:** `Weight tensor count mismatch: graph has 291 tensor IDs, expected
  195 weights`.
- **Root cause:** Phi-3 ships **fused** `qkv_proj` / `gate_up_proj` (one tensor
  each) on disk, but the graph builder allocates **separate** q/k/v and gate/up
  tensors → 291 graph slots vs 195 on-disk.
- **Fix:** The loader walks the 291 graph IDs and resolves each as a direct
  lookup or a **byte sub-slice** of the fused tensor — splitting fused→separate at
  load time.
- **Lesson:** On-disk layout (fused) and graph topology (split) are independent
  contracts; **the loader is the reconciliation layer.** A count check at the seam
  catches it loudly.

### 2.3 A second hardcoded init silently clobbers a correct allocation
*`KV_CACHE_AND_GRAPH_CAPTURE.md` · Closed by `f9eb9a5`*

- **Symptom:** SmolLM2-1.7B (32 MHA KV heads) OOMs at 24 GB; TinyLlama (4 GQA KV
  heads) survives — same code.
- **Root cause:** `construction.rs` hardcoded `batch=32` when initializing the KV
  cache, **right after** the loader had correctly allocated it at `batch=1`. The
  second call silently won with a 32× oversized cache. At batch=32, MHA SmolLM2 ≈
  24 GB; GQA TinyLlama (4× smaller KV) ≈ 2.9 GB and "got lucky."
- **Lesson:** A correct allocation followed by a second hardcoded init silently
  wins. **GQA's 4–8× smaller KV cache masks an oversizing bug** and only blows up
  on a large MHA model. "Works on the test model" can mean "its KV factor hid the
  bug."
- **Why hard:** The clobber produced a *correct-looking* log line; the bug only
  manifested as OOM on a specific (high-KV-head MHA) model class.

### 2.4 A consistency check that passed because both sides were wrong
*`QWEN_SERVING_BLOCKERS.md` Bug 1 · Closed by `428ac99`*

- **Symptom:** No crash, no error — loads 219 of 290 tensors, serves, produces
  garbage attention. (Further masked by §2.5 until raw-greedy probing.)
- **Root cause:** `has_attention_bias` was hardcoded `false`, so **both** the
  graph allocation **and** the weight-name list agreed on "no bias" (219/219).
  The count check therefore *passed*, and the loader silently **ignored the 72
  on-disk q/k/v biases**. (Qwen2/2.5 ship q/k/v bias unconditionally; the config
  `attention_bias` field only gates `o_proj`.) A unit test even **asserted** the
  wrong assumption.
- **Fix:** Probe the checkpoint for `…q_proj.bias`; thread the real value through
  graph + name-list via a `has_attention_bias` metadata field.
- **Lesson:** **A consistency check between two values derived from the same
  assumption is worthless** — the count matched *because* both sides were wrong in
  agreement. Validate against ground truth (the checkpoint). And a config flag's
  meaning may be narrower than its name (`attention_bias` gates only `o_proj`).
- **Why hard:** Silently-dropped weights produce plausible-but-wrong output, not
  a crash — and a unit test actively asserted the wrong behavior, giving false
  confidence.

### 2.5 A loaded weight that's never consumed (stale "blocked-on-X" TODO)
*`QWEN_SERVING_BLOCKERS.md` Bug 2 · Closed by `428ac99`*

- **Symptom:** Even with §2.4 fixed and biases loaded, q/k/v still run without
  bias — the bias tensors are dead.
- **Root cause:** The decomposer took `_q_bias`/`_k_bias`/`_v_bias` (unused) with
  a stale `// TODO: requires broadcast support` — but the `BiasAdd` op + CUDA arm
  had existed for ages (used by bge, gpt_neox, bloom, gemma2). The capability
  landed; the consumer was never rewired.
- **Lesson:** A **"blocked on missing feature X" TODO outlives the feature
  landing.** Loading a weight is not consuming it; an allocated-but-unread tensor
  is a silent no-op.
- **Why hard:** §2.4 and §2.5 both had to be fixed before bias would apply —
  fixing either alone changes nothing observable.

### 2.6 Tied lm_head unhandled
*`QWEN_SERVING_BLOCKERS.md` Bug 3 · Closed by `428ac99`*

- **Symptom:** `Missing 1 required weights from model file` at load.
- **Root cause:** The graph allocated an `lm_head` tensor unconditionally; Qwen2.5
  has `tie_word_embeddings=true` and no on-disk `lm_head.weight`.
- **Fix:** `lm_head: Option<TensorId>` (None = tied); reuse `token_embeddings`
  with `trans_b: lm_head.is_none()` (tied `embed_tokens` is `[vocab, hidden]`, so
  the lm_head Gemm must transpose).
- **Lesson:** Tied embeddings are a per-model config fact, not a default; the
  lm_head Gemm's transpose flag depends on whether you're reusing the
  `[vocab, hidden]` embedding matrix. The right precedent (Gemma) already
  existed — it just wasn't applied to the new family.

### 2.7 Wrong chat template → degenerate output indistinguishable from a numerics bug
*`QWEN_SERVING_BLOCKERS.md` Bug 4 · Closed by `b849e26` (correctness re-verify PENDING)*

- **Symptom:** Loads + serves cleanly (synthetic 5/5, sharegpt 6/6), but the
  correctness eval scores **0/8** with degenerate output (`numel LTR numel LTR
  …`). Log: `Could not auto-detect chat template, using LLaMA-2 format as
  fallback`.
- **Root cause:** The template detector had no `qwen` arm → fell back to LLaMA-2
  `[INST]…[/INST]` framing. **Qwen is ChatML** (`<|im_start|>…<|im_end|>`);
  LLaMA-2 framing is out-of-distribution → garbage.
- **Fix:** Add `qwen → ChatML`; plus a `probe_raw_greedy.py` hitting
  `/v1/completions` (no chat template) to test forward-numerics *independent* of
  the template.
- **Lesson:** **Wrong prompt framing produces degenerate-but-not-crashing output
  that is indistinguishable from a forward-numerics bug.** A liveness/throughput
  bench (5/5 OK) says *nothing* about correctness. You must isolate the template
  (raw-completion probe) before trusting any quality signal.
- **Why hard:** Every quality signal used `/v1/chat/completions`, so the template
  bug **masks** any forward bug — which is exactly why Qwen correctness is still
  formally PENDING.

---

## Theme 3 — Kernel numerics

### 3.1 Missing warp-max broadcast corrupts softmax past 8 tokens
*`PAGED_KV_EXECUTION_DISCONNECT.md` · Closed by `6e44f4e`*

- **Symptom:** Degenerate stuck-token output `"IN IN IN…"` — but **only** for
  contexts > 8 tokens; ≤ 8 tokens were correct.
- **Root cause:** After a `__shfl_down_sync` warp reduction, **only lane 0 holds
  the true max**; the kernel then ran `expf(qk - local_max)` on *every* lane using
  its partial max → over-counted exp → corrupted softmax. With 8 warps ×
  1 token/warp, contexts ≤ 8 tokens only touched lane 0 (correct max) and were
  *accidentally* right. (The V1 kernels were clean — they broadcast via shared
  memory.)
- **Fix:** `local_max = __shfl_sync(0xffffffff, local_max, 0)` after each warp-max
  reduce.
- **Lesson:** **`__shfl_down_sync` leaves the reduced value only on lane 0** —
  every other lane needs an explicit `__shfl_sync(…, 0)` broadcast before using
  it. A reduction that "works" on small inputs may only be exercising the one
  lane that holds the correct partial.
- **Why hard:** Silent for all contexts ≤ 8 tokens → short test prompts passed.
  **Found two ways:** diffing control-vs-paged server logs (a config line
  differed → §3.2), and the **gpuemu GPU-less oracle** — a faithful numpy port of
  the `.cu` softmax (`gpuemu/diff_fuzz_paged.py`) that reproduced the bug with no
  GPU at all.

### 3.2 A harmless log discrepancy as the breadcrumb to a real bug
*`PAGED_KV_EXECUTION_DISCONNECT.md` · Closed by `5296c26`*

- **Symptom:** The "Inferred model config" log line differed between control and
  paged-ON (32 layers / head_dim=128 vs TinyLlama's 22 / 64).
- **Root cause:** The `infer_*` config functions had no `PagedAttentionV2` arm →
  fell back to hardcoded defaults. Confirmed **not** the numerics cause (the CUDA
  forward doesn't read those fields) — but it's what *pointed at* the paged path
  and led to §3.1.
- **Lesson:** **A harmless-looking config discrepancy in a log line can localize a
  real bug elsewhere.** Diffing two server logs line-for-line is cheap and
  high-value. Not every difference is *the* bug — but it tells you which path to
  suspect.

### 3.3 Dead code is unverified code (GQA stride + layer_idx + missing kernel)
*`PAGED_KV_EXECUTION_DISCONNECT.md` · Closed in the `6e44f4e` bridge landing*

- **Symptom:** "The kernel's already written, just wire it up" turned out to hide
  three real defects.
- **Root cause:** (a) the paged kernel indexed K/V with `num_heads` not
  `num_kv_heads` → correct only for MHA, **wrong for any GQA model**; (b)
  `layer_idx` hardcoded to 0 → multi-layer models read only layer 0; (c) **no
  scatter/append kernel existed at all.**
- **Lesson:** **"Dead code that's already written" is unverified code** — wiring
  it up routinely surfaces multiple latent defects. A kernel indexing with
  `num_heads` instead of `num_kv_heads` is invisible on MHA and only breaks under
  GQA.

---

## Theme 4 — Routing / execution-disconnect (the wrong code path silently runs)

### 4.1 Two entry points drift; per-step state frozen in one of them
*`PAGED_BATCH_DECODE_CONTAMINATION.md` · Closed by `68e6e71`*

- **Symptom:** Concurrent batch=4 collapses to `\nWHERE2.\nWHERE2.…` (stuck-token
  loop); probe FAIL 4/4. Sequential batch=1 is the deterministic reference.
- **Root cause:** `forward_decode()` — the decode entry the CUDA serving loop
  *actually* routes through — **lacked the paged-state upload** (`block_tables`
  / `seq_lens`) that `forward()` has. So at decode those device buffers were
  never re-uploaded → **frozen at the last *prefill* upload** (request 1's
  `seq_lens=[13,0,0,0]`) → the paged kernel read a single-request prefill state
  for a 4-request decode batch → garbage. (And: decode routes through
  `forward_decode` because `use_cuda_graphs = is_cuda()` is unconditionally true
  — **independent of `RULLUR_DISABLE_CUDA_GRAPH`**, which only controls whether
  capture is *attempted*.)
- **Fix:** Extract `upload_paged_state(...)` and call it from **both** `forward()`
  and `forward_decode()`.
- **Lesson:** **Two entry points for the same operation will drift** — per-step
  state uploaded in one but not the other freezes at its last value. A device
  buffer that's never re-written silently retains stale data (no "uninitialized"
  error, just wrong numbers). And an env flag's *name* may not gate what you
  think (`DISABLE_CUDA_GRAPH` ≠ "don't use the graph method").
- **Why hard / mis-attributed:** Proven empirically, not by inspection: a host
  probe inside `forward()`'s upload block **never fired** (`count=0`) while the
  device readback showed frozen prefill `seq_lens`. **It also retroactively
  re-explained an earlier "FP-noise" verdict** — a prior batch=1 paged run scored
  `n_same=0/5` and was filed as acceptable FP-noise; it was actually the *milder*
  off-by-one form of this same frozen-state bug. **A whole prior "acceptable
  FP-noise" conclusion was a misdiagnosed correctness bug.**

### 4.2 A managed-but-unconsumed subsystem (dormant landmine)
*`PAGED_KV_EXECUTION_DISCONNECT.md` · Closed by `9942210`+`6e44f4e`*

- **Symptom:** None yet — a dormant landmine. The forward ignored `PagedKVCache`
  and `block_tables` (both `_`-prefixed) and ran the contiguous path with a single
  global `current_request_id`, while the batcher thought it had 8 slots and the KV
  cache had 1.
- **Lesson:** **A managed-but-unconsumed subsystem** (a radix cache updated every
  request but never *read* by the forward) is a correctness landmine, dormant only
  because an unrelated throttle keeps the dangerous path unexercised. **Capacity
  must be a single source of truth** across scheduler and cache.
- **Why hard:** Found by code-architecture review, not a failing run — the test
  workloads never sustained >1 concurrent decode.

---

## Theme 5 — Scheduler bugs masquerading as logging / data problems

### 5.1 A 197 MB log flood that was a scheduler over-scheduling bug
*`KV_CACHE_OUT_OF_SLOTS_LOG_FLOOD.md` · Closed by `3beec3f`*

- **Symptom:** `onstart.log` = **197 MB / 682,541 lines** of `CUDA KV cache out
  of slots` at ~48,000 lines/sec. Bench still reported 5/5 (non-fatal
  backpressure).
- **Root cause:** First framed as "logging hygiene" — **wrong.** The active
  scheduler (`ChunkedPrefillScheduler`) had **no request-count cap**, only a
  token budget; each decode request costs 1 token, so up to 4096 decode requests
  packed into one batch against a 1-slot KV cache. The `min(max_batch_size,
  gpu_max_batch)` clamp reached the *other* scheduler but not this one.
- **Fix:** Thread `max_batch_size` into the chunked scheduler and break when the
  batch is full. The error becomes a genuine invariant alarm again.
- **Lesson:** **A log flood is a symptom; "just downgrade the log level / add
  backoff" treats the symptom and hides the over-scheduling bug.** When you have
  two schedulers, a clamp threaded into one but not the other is the classic gap.
- **Why hard / one cause, three disguises:** The flood **masked** real errors
  (grep drowned), and the over-scheduling **also** starved decode → "sharegpt
  empty-string" failures that looked like a separate dataset bug. One root cause
  wore three disguises (log flood, empty outputs, "logging hygiene").

### 5.2 Mutually-exclusive subsystems, non-exclusive bookkeeping
*`CHUNKED_COMPLETE_HITS_UNDRIVEN_BATCHER.md` · Closed by `3d611b5`*

- **Symptom:** 19 one-shot `Request RequestId(N) not found` ERROR lines at
  completion. Bench passes; generation correct.
- **Root cause:** Requests were enqueued into **both** schedulers, but `step`
  drives only the chunked one. At completion, cleanup unconditionally called the
  **never-driven** `ContinuousBatcher::complete_request`, which looked up its
  (empty) `.running` map and returned "not found."
- **Fix:** Guard the batcher calls behind `chunked_scheduler.is_none()` (exactly
  one scheduler is live).
- **Lesson:** **When two subsystems are mutually exclusive, feeding state into
  *both* but driving *one* guarantees a teardown lookup miss in the idle one.**
- **Why hard:** Always present but **buried under the 682K-line flood (§5.1)** —
  only visible once that was removed. One bug hiding another.

---

## Theme 6 — Mis-attribution arcs ("we were debugging the wrong thing")

### 6.1 "It hangs for 25 minutes" — actually lost logs + infra stall
*`PHI3_INFERENCE_BROKEN.md` #3 · Retracted (mis-attribution)*

- **Symptom (claimed):** Phi-3 cell "timed out at 25 min with no marker" → framed
  as a load/serve hang.
- **Reality:** Two cells wedged in the **vast.ai bootstrap tar-extraction** (disk
  I/O stuck *before* `rullur serve` started) — an infra problem. A third cell
  actually ran its bench (fast reshape errors = §2.1, **not a hang**) but **lost
  its logs** when the driver was killed before its `finally: destroy_instance`
  cleanup uploaded them.
- **Fix:** Observability — bounded `wait_for_server` curl (`--max-time`) + mirror
  logs to B2 *on an interval*, so a stall can't present as a lost-log "hang."
- **Lesson:** **"It hangs" is usually a missing-observability artifact.** A
  timeout with no logs has at least three innocent explanations (infra bootstrap
  stall, lost-log-on-teardown, fast-error-then-killed) before you should believe
  your own code hangs. Bound every wait; mirror logs *before* teardown.

### 6.2 Decode-TPOT: launch-bound vs kernel-bound (the four-wrong-models arc)
*`PAGED_DECODE_KERNEL_IS_BATCHED.md` + DECISIONS D024–D031*

This is the crown jewel — a chain where **each measurement overturned the
previous step's mental model.** Full numbers in
[`STATE_OF_THE_PROJECT.md` §2](../STATE_OF_THE_PROJECT.md). The arc:

1. **D024:** "batch>1 is a serial per-request launch loop" → no win. **Refuted
   (D025):** that loop is the *flat* path; the *paged* kernel is genuinely
   batched (`dim3(batch, heads)`, one launch).
2. **D026:** profiling shows the **host path** is the batch>1 killer —
   `prepare_for_decode_batch` resizes every activation every step (5025µs@batch2
   vs 57µs@batch1).
3. **D027:** a buffer free-list pool fixes it (host_us 22× drop, +61% sharegpt).
   Now "launch_us dominates → CUDA graphs are the lever." **Refuted (D028).**
4. **D028:** CUDA-event timing shows `launch_overhead_us ≈ 0` — the GPU is busy
   the entire time; decode is **kernel-bound**, not launch-bound. *(The prior
   `kernel_us=0` was a no-op synchronous-call confound; a later event read while
   still pending was silently zeroed by `unwrap_or` — two broken profilers.)*
5. **D029:** the GEMM-merge fuses cut kernel time only ≤3% — not the lever.
6. **D030:** batch>1 **is** a realized **×3.17** aggregate win (505 vs 159 tok/s)
   once the pool lands and the workload forces batch=4.
- **Lesson:** **"TPOT is high → it's launch overhead → fix it with CUDA graphs"
  is a seductive wrong model.** A serial loop, per-step host overhead,
  launch-bound, and kernel-bound are four different worlds with four different
  fixes; only instrumentation tells them apart — **and you must verify the
  profiler measures what you named** (a synchronous call made `kernel_us` a lie).

### 6.3 The actual host-path culprit: per-step `cudaMalloc`/`cudaFree`
*`DECODE_BATCH_BUFFER_REALLOC.md` · Closed by `eb7e2ab`*

- **Root cause:** At batch>1, every decode step resized every activation's batch
  axis → each resize = **cudaMalloc + a zeroing H2D copy (synchronizes) +
  cudaFree** + cache clear. ~12–20 resizes/step × ~250µs ≈ 5 ms/step of pure host
  sync — the only host branch differing between batch=1 and batch>1.
- **Fix:** A device-buffer **free-list pool** keyed by `size_bytes` (reuse a freed
  same-size buffer; no malloc, no zeroing). Chosen over a high-water-mark variant
  because it needs **no change to the shape-morph state machine** (correct by
  construction). Safe to skip zeroing — resized buffers are transient activations
  always overwritten before read.
- **Lesson:** **A steady-state hot loop must never allocate.** Per-step
  `cudaMalloc`/`cudaFree` (and the zeroing copy inside allocation) each
  synchronize the stream and can dwarf the actual kernel time. A free-list pool
  makes resize O(1) and sidesteps the riskier refactor.

### 6.4 A scary metric that was a measurement artifact (1s TTFT)
*`STREAMING_DISPATCH_TTFT_DROP.md` + `FIRST_CROSS_ENGINE_NUMBERS.md` · Closed by `af473c2`*

- **Symptom:** rullur TTFT p50 ≈ **1 second** vs vLLM's 12 ms — an alarming 85×
  gap.
- **Root cause:** `/v1/chat/completions` returned a **single JSON body even when
  `stream=true`**, so the bench's SSE loop never saw per-token chunks; its non-SSE
  fallback then computed TTFT as **total** request wall-time. The number was real
  (it's the wall-time the user pays) but the *interpretation* was wrong.
- **Fix:** Branch on `request.stream` and delegate to the SSE handler. Pure
  routing. (TTFT then dropped 19–28×; the residual ~5× is the *real* compute gap.)
- **Lesson:** **A metric can be technically correct and interpretively false.**
  Before optimizing a scary number, confirm the *measurement path* (SSE vs
  non-SSE fallback) measures the quantity you named. The "85× compute gap" was a
  routing bug.

---

## Theme 7 — Latent correctness gaps (open; not yet bugs in the wild)

### 7.1 Sliding-window attention is unexpressible in the op schema
*`PHI3_SWA_NOT_MODELED.md` · Open (P3)*

- **Gap:** `MicroOpType::FlashAttention` has **no `sliding_window` field** — SWA
  cannot be expressed. Phi-3-mini has `sliding_window=2047` over a 4096 context;
  the decomposer emits plain causal attention.
- **Lesson:** For `seq_len ≤ window`, full-causal attention is **identical** to
  windowed — so SWA models pass *all* short-prompt tests and only diverge past the
  window. **A missing op-schema field (not a kernel bug) can make an entire model
  class quietly wrong at long context.** Short-prompt verify cells structurally
  cannot catch it.

### 7.2 GEMM transpose convention blocks a "trivial" fused follow-on
*`PHI3_GEMM_TRANSPOSE_CONVENTION.md` · Open (design-blocked)*

- **Gap:** All 7 Phi GEMMs use `trans_b:false` (`input @ W`) vs LLaMA's
  `trans_b:true` (HF convention). A "verbatim-fill" fused-QKV follow-on would be a
  dimension mismatch (3072 ≠ 9216) and silently produce wrong Q/K/V.
- **Lesson:** **"Already fused on disk → just emit the fused op" breaks when the
  model uses a different transpose convention.** Coherent generation proves
  *internal consistency*, not *HF parity* — don't assume `trans_b:false` is right
  *or* wrong until a bit-exact HF-logit compare exists. (Good outcome: a worktree
  fork found the mismatch and **stopped without shipping a guess.**)

### 7.3 A fallback counter that lied
*`PHI3_INFERENCE_BROKEN.md` #2 · Open/unverified (demoted)*

- **Gap:** head_dim=96 flash-attention correctness is unverified; the live path
  routes to a head_dim-agnostic kernel (`for d in 0..head_dim`, no 64/128 gate)
  and runs without crashing — but "routes" ≠ "correct vs HF reference."
- **Lesson:** **A fallback *counter* can lie** — the `466,080 fallback` line was an
  artifact (`.map(|_| true)`, no real fallback). "Routes to a kernel and doesn't
  crash" answers the *crash* question, not the *correctness* question. **Separate
  "serves" from "serves correctly vs reference."** A silent `else { fprintf }`
  no-op in dead kernels is a latent footgun.

---

## Theme 8 — Dead-code wire-ups (verified non-bugs that teach FP-noise)

These shipped *correct* but each closed a "dead code is unverified" gap and
sharpened the FP-noise-vs-wiring-bug distinction.

- **8.1 Fused-QKV** (`FUSED_QKV_PROJ_WIREUP.md`, `e80c7e3`): fusing 3 GEMMs into 1
  changes the FP accumulation order → bit-different logits → near-tie argmax
  flips. **9/11 byte-identical + 0 diverge-from-char-0** rules out a wiring
  permutation; the residual is acceptable FP-noise. **Cross-host divergence
  (different driver/GPU → different tiling) is larger than same-host — so a fair
  A/B must be same-instance.**
- **8.2 Fused-MLP** (`FUSED_MLP_GATE_UP_WIREUP.md`, `feae70d`): a 2-way *equal*
  split is numerically more stable than QKV's 3-way GQA split → produced **no**
  FP-noise divergence (5/5 byte-identical), cleaner than the QKV fuse.

---

## Theme 9 — Infrastructure gotchas (about *running* experiments, not the engine)

Worth a consolidated note for anyone writing about cloud-GPU experiment harnesses:

- **A `SUCCESS rc=0` marker can mask engine errors.** The cell driver treats
  engine errors as non-fatal and emits SUCCESS even when the bench is 0/5 — you
  must pull artifacts and `grep` the log to know the truth. (Recurs across §1.1,
  §1.2, §5.1.)
- **Logs upload only at cleanup; killing the driver before `finally:
  destroy_instance` loses them** — which turned a fast repeated error into an
  apparent "hang" (§6.1). Mirror logs on an interval; bound every wait.
- **vast.ai bootstrap tar-extraction can wedge** (disk I/O stuck before serve
  starts) — looks like a model hang, is pure infra.
- **One loud flood masks quieter real errors in grep** (§5.1 hid both §2.1 and
  §5.2). Removing a flood at the source routinely *reveals* the next finding.
- **Prebuilt GPU wheels target a moving compute-capability set** — a "latest"
  wheel can silently drop your arch (`SGLANG_WHEEL_SM89.md`: a wheel shipped only
  sm100 ops, unusable on sm_89). Pin to a version that bundled your SM, or build
  from source.
- **Killing a driver ≠ stopping the cloud instance** — the onstart keeps billing.
  Always destroy the instance via API *first*, then stop the driver, then verify
  0 instances.

---

## Reuse map — turning this into external content

The user-facing value here is that **every entry is a self-contained story with
a transferable lesson.** Suggested cuts:

| Audience / format | Best entries |
|---|---|
| **Conference talk** "Debugging the wrong thing: an LLM inference engine's mistakes" | The four mis-attribution arcs (§6.1–6.4) + the meta-lessons. The decode-TPOT arc (§6.2) alone is a full talk. |
| **Blog: "Bugs that only your *second* model finds"** | §2.1 (vocab padding), §2.3 (GQA-masks-OOM), §3.3 (MHA-masks-GQA-stride) — all "works on the test model" stories. |
| **Blog: "Silent-wrong-math in ML systems"** | §2.4 (consistency check both-wrong), §2.5 (unconsumed weight), §2.7 (template vs numerics), §3.1 (warp-max). |
| **Onboarding doc** "How we verify correctness here" | The verification-grammar note + §8 (FP-noise vs wiring) + the cloud-experiment gotchas (§9). |
| **CUDA-specific writeup** | §3.1 (`__shfl_down_sync` only-lane-0), §1.3 (graph bakes shapes), §6.3 (hot loops must not allocate), §1.4 (deferred sync errors). |
| **"Measure, don't guess" methodology piece** | §6.2 + §6.4 — both are "the scary number was a measurement artifact / wrong mental model." |

**Status note:** entries marked *Open* / *PENDING* are honest open items, not
finished stories — flag them as such if used externally. The Qwen forward
correctness (§2.7) is the live one to watch: its re-verify cell will either close
it cleanly or promote it to a forward-numerics bug.
