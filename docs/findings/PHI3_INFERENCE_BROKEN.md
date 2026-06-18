# Finding: Phi-3 loads cleanly but inference was broken (input_ids buffer + vocab_size reshape mismatch)

## Status

**Phi-3 SERVES end-to-end on CUDA as of `bfb0555` (verified 2026-06-18, run
`20260618-2100-phi3-vocabfix-verify`: synthetic 5/5, 13952 input tokens, 599
output tokens, zero reshape errors). Primary bug #1 Closed by `d09e520`; the
real Phi-3 blocker #4 Closed by `bfb0555`.** Phi-3
**load** is grid-verified working end-to-end on a 4090 (run
`20260618-1009-phi3-loadverify`): 195 on-disk weights → 291 graph tensors
(fused QKV/gate_up split, `947eab1`), 451-op graph, BF16 KV cache, Cuda
backend, startup `fallback_count=0`. Phi-3 **inference** was blocked by the
universal input_ids ordering bug (#1, now fixed on LLaMA). After that fix,
Phi-3 gets past prefill but every decode step fails at the output reshape
(#4). The earlier "load/serve **hang**" attribution (#3) was a
**mis-attribution**: the 1348 and verify2 cells wedged in the vast.ai
Bootstrap tar-extraction phase on bad instances (disk-I-O wedged), and
verify3 completed its bench (reshape errors throughout) but lost its logs
when `run_cell.py` was TaskStopped before its `finally: destroy_instance`
ran. A good-instance run with the `a2541b0` observability payload captured
the real failure mode — a fast reshape error, **not** a hang.

1. **`Host copy size mismatch for BufferId(N): N != 4` at `set_input_ids`
   (PRIMARY) — UNIVERSAL ordering bug — Closed by `d09e520`.** NOT
   phi-specific. `SessionBackedModel::forward` called `set_input(0, ...)`
   (the host→device copy) **before** `prepare_for_prefill(seq_len)` (the
   resize). The `input_ids` device buffer is allocated at the decode shape
   `[1,1] U32` = **4 bytes for every model** (LLaMA `model_loader.rs:865` and
   Phi `:940` are identical), so ANY prefill chunk > 1 token copies
   `seq_len*4` bytes into a 4-byte buffer and is rejected by the strict
   size-equality check in `copy_host_into_buffer` (`rullur-cuda/src/lib.rs:2969-2988`).
   Decode (seq_len=1) works because 4==4 — which is why only the first
   (prefill) step died. Same root as the CUDA-graph capture bug class
   (`KV_CACHE_AND_GRAPH_CAPTURE.md`). **Fix (`d09e520`):** reorder `forward()`
   to call `prepare_for_prefill(seq_len)` before `set_input`, mirroring the
   already-correct embeddings path (`tokenization.rs:96-104`). **VERIFIED on
   the LLaMA slice** by run `20260618-1318-tl-inputids-verify` (TinyLlama-1.1B,
   4090, capture OFF, snapshot `d09e520`): synthetic 5/5, 13952 real input
   tokens, TTFT p50 78 ms, TPOT p50 7.5 ms, zero errors — multi-token prefill
   + decode serve correctly on HEAD. The `N != 4` class is closed for
   LLaMA-family. For Phi-3, the fix lets prefill get past the copy, but a
    phi-specific hang remains (see #3).
2. **head_dim-96 flash-attention — UNVERIFIED for correctness, but no-crash
   now confirmed; demoted (was overclaimed "not a blocker", then the leading
   hang suspect, now answered-as-not-the-blocker).** **Update 2026-06-18
   (`bfb0555` verify cell):** Phi-3 now serves end-to-end (synthetic 5/5, 599
   real output tokens) — the flattened-GQA head_dim-96 path ran the full bench
   without crashing or hanging, so an *arithmetic crash/hang* at head_dim=96
   is ruled out. What remains **unverified** is whether the logits are
   *correct vs HF* (a separate correctness cell, not just "serves"). The
   reshape (#4) was the actual blocker, not this kernel. The 2026-06-18
   code-dive established only
   that the live `MicroOpType::FlashAttention` path **routes** to
   `attention_helpers.cu` flattened-GQA kernels
   (`launch_flattened_attention_gqa_fp32` / `_decode_gqa_fp32` /
   `_decode_gqa_bf16_cache`, `lib.rs:656-672` → `1544-1833`) which take
   `head_dim` as a **runtime int with no 64/128 gate** — it did NOT establish
   that those kernels are **correct** for head_dim=96. The templated
   `bf16`/`fp8`/`v2`/`fused_rope` kernels with the silent `else { fprintf }`
   no-op are dead on the live path (no decomposer emits those op types), and
   the `FlashAttention` counter cannot increment under current dispatch (the
   arm is `.map(|_| true)`; `execute_micro_op` records fallback only on
   `Ok(false)`; no internal `record_fallback`) — so the 466,080 figure from
   run `20260618-1009` is a counter artifact, not a real no-op. **But the
   `20260618-1348` cell hung**, so the flattened kernel's behavior at
   head_dim=96 (hang? wrong output? deadlock in the BF16 decode-cache path?)
   is unverified and the leading suspect for the remaining Phi-3 blocker.
   **Code-level refinement (2026-06-18, `attention_helpers.cu` read):** the
   flattened-GQA kernels are **head_dim-agnostic** — every inner loop is
   `for (int d = 0; d < head_dim; d++)` (lines 76/98/116/290/311/329/388/409/427)
   with `head_dim` a runtime int and no shared-memory tile sized to a fixed
   head_dim. So an *arithmetic* head_dim=96 bug is **unlikely**. Two structural
   facts re-rank the hang suspects: (a) the launchers use `dim3 block(1)` (lines
   459/528/576) — one thread per `(q_pos, q_head, batch)` block, serial over
   `kv_seq_len × head_dim` ×3 passes; correct but **very slow** for long prefills,
   enough to blow per-request timeouts and masquerade as a hang; (b)
   `CUDA_CHECK` calls `exit(EXIT_FAILURE)` (line 29), so a launch *failure*
   crashes (observable), it does not hang — a true hang is a Rust-side block,
   not a kernel fault. **Re-ranked suspects:** SWA (phi-3 sliding-window
   attention — these kernels walk the *full* `kv_seq_len` with no window clamp,
   so a phi graph that emits SWA may pass a windowed mask the kernel ignores or
   a `kv_seq_len` that grows unbounded) > phi graph / executor block >
   slow-prefill-timeout > head_dim-96 kernel arithmetic (now least likely).
   The `a2541b0` re-run captures the actual error and settles this.
3. **Phi-3 "load/serve hang" — RETRACTED (was a mis-attribution).** Run
   `20260618-1348-phi3-inputids-verify` (snapshot `d09e520`) appeared to time
   out at 25 min with no marker and an empty results bucket, and the rullur
   server log was destroyed with the instance (the per-engine log is uploaded
   only at cleanup, which never ran; `wait_for_server`'s curl had no
   `--max-time`). That framed #3 as a "load/serve hang." It is NOT. The
   `a2541b0` observability re-runs settled it: the 1348 and verify2 cells
   wedged in the vast.ai Bootstrap tar-extraction phase on bad instances
   (disk I/O wedged at `Extracting uv-venv-*.tar.gz`, before `rullur serve`
   ever started) — a vast.ai instance problem, not a rullur problem. verify3
   (2026-06-18, `a2541b0` payload) on a fresh instance loaded Phi-3 cleanly
   (~20s: 195 weights, Cuda, BF16 KV cache, 451-op graph, 32 layers / 32
   heads / 32 kv_heads / head_dim=96 / hidden=3072, /health/ready 200) and
   then served the bench where **every step fails fast** with the reshape
   error in #4 — a fast error, not a hang. (verify3's onstart.log + bench
   JSON were lost when `run_cell.py` was TaskStopped before its
   `finally: destroy_instance` ran; the B2 results bucket for verify3 is
   empty. The verbatim error below is from the live onstart.log read before
   the instance was destroyed, and it matches `session_model.rs:702/:740`
   verbatim — strong evidence the capture was real.) The real blocker is #4.
4. **Phi-3 decode reshape `incompatible shapes` — the REAL blocker — fix
   shipped, pending GPU verify.** Every inference step fails with
   `Step error: Backend error: Failed to reshape output:
   ShapeError/IncompatibleShape: incompatible shapes`. Root cause: a
   **vocab_size mismatch** between the tokenizer and the model's lm_head.
   `SessionBackedModel::forward` reshapes the decode output as
   `ndarray::Array2::from_shape_vec((1, self.vocab_size), output_f32)`
   (`session_model.rs:738-741`), where `self.vocab_size` was sourced from
   `tokenizer.get_vocab_size(true)` (`construction.rs:149`). But the graph's
   output tensor is the lm_head logits `[batch, seq, metadata.vocab_size]`,
   and `metadata.vocab_size` comes from `config.json`. Phi-3 **pads its
   lm_head/embedding above the tokenizer's reported vocab**: `config.json`
   declares `vocab_size = 32064` (lm_head `[3072, 32064]`), but the tokenizer
   only defines ids up to ~32014 (base BPE 32000 + 14 added tokens; the
   trailing ~50 ids 32015–32063 are reserved/unused). So the decode output
   has `32064` floats while `self.vocab_size = 32014` → `from_shape_vec`
   rejects it with `incompatible shapes` (32064 ≠ 32014). Decode fails on
   every step; short prefills (`seq_len*32064 < 32014`) fail too, longer
   prefills pass the reshape but slice the wrong window. **LLaMA-family
   works only because its tokenizer size equals its config size** (TinyLlama:
   config 32000 == tokenizer 32000, no padding gap) — so the latent bug never
   triggered there. This is a universal latent bug for any model that pads
   the lm_head above the tokenizer vocab (Phi-3, and likely others).
   **Fix (this commit):** source the reshape/sampling vocab from the **graph**
   — added `Engine::infer_vocab_size(&session)` (`construction.rs`) that
   reads the graph output tensor's trailing dim (the lm_head logits size =
   `metadata.vocab_size`), mirroring how `num_layers`/`head_dim`/`hidden` are
   already graph-inferred. `with_draft_session` now uses
   `Self::infer_vocab_size(&session).unwrap_or(tokenizer_vocab)` for
   `SessionBackedModel.vocab_size` (the reshape), `Engine.vocab_size`
   (sampling + the `id_to_token` table — harmless: gap ids decode to
   `<unk:N>` via the existing `unwrap_or_else`), and the speculative config.
   The `id_to_token` table (`tokenization.rs:43-50`) is built over
   `0..vocab_size`; with 32064 it produces `<unk:N>` for the reserved ids,
   which the model won't generate — no crash. **Pending:** a Phi-3 verify cell
   against the snapshot built from this commit (the `vocab=32064` line in the
   inferred-config log will confirm the fix is active). GPU-verify before
   marking Closed.

## Evidence — run `20260618-1009-phi3-loadverify` (4090, sm_89, capture OFF, snapshot `331529e`)

Load phase (clean, 17s, `09:17:39 → 09:17:56`):

```
INFO  rullur_api::model_loader: Loaded 195 weight tensors
INFO  rullur_api::model_loader: Initializing backend: Cuda
INFO  rullur_api::model_loader: KV cache initialized batch=1 dtype=BF16
INFO  rullur_api::model_loader: Built graph with 451 ops, 775 tensors
INFO  rullur_api::model_loader: Loading 291 Phi-3 weight tensors (227 from disk, splitting fused QKV + gate_up)...
INFO  rullur_api::model_loader: Successfully loaded all 291 Phi-3 weights
INFO  rullur_api::engine::construction: Inferred model config: 32 layers, 32 heads, 32 kv_heads, head_dim=96, hidden=3072
INFO  rullur_api::engine::construction: CUDA graph capture disabled (sm_version=89, disabled=true, auto_on=true, forced=false)
INFO  rullur_api::model_loader: ✓ Model loaded successfully!
```

Startup `/health/ready`: `{"ready":true,"model_loaded":true,"backend":"Cuda","fallback_count":0}` — load PASS.

Inference phase (every request fails at the first step, before GPU compute).
This run was on snapshot `331529e`, **before** the `d09e520` input_ids fix, so
the primary failure here is #1 (`Host copy size mismatch`); the reshape line
in this log is a downstream cascade of the failed `set_input_ids` on the same
step, **not** the independent #4 vocab_size reshape bug (which only became
visible after `d09e520` let prefill past the copy):

```
ERROR rullur_api::engine::step_loop: Step error: Backend error: Failed to set input_ids: Backend error: Host copy size mismatch for BufferId(127): 148 != 4
ERROR rullur_api::engine::step_loop: Step error: Backend error: Failed to reshape output: ShapeError/IncompatibleShape: incompatible shapes
... (flood — every decode step)
```

Bench:

| Suite     | Engine | OK/Total | errors |
|-----------|--------|---------:|-------:|
| synthetic | rullur | 0/5      | 5 (empty-string) |
| sharegpt  | rullur | 0/6      | 6 (empty-string) |

Post-bench `/health/ready`: `fallback_count: 466080, fallbacks_by_op: {FlashAttention: 466080}`.

**GPU was idle the entire bench** — `gpu_timeline.jsonl` shows
`utilization_gpu: 0`, `memory_used: 12` MB, P8, ~31 W for all samples. No
request ever reached GPU compute (all died at `set_input_ids`), so the
466,080 flash fallbacks are counter increments only, not real compute.

Marker landed `SUCCESS rc=0` — the standard `run_cell.py` gotcha: the
payload treats engine errors as non-fatal and still emits marker SUCCESS.
Pull the B2 artifacts to interpret (see `runs/20260618-1009-phi3-loadverify.md`).

## Reproduction

```
python3 scripts/run_cell.py \
  --cell-id phi-3-mini:rullur:4090 \
  --hf-name microsoft/Phi-3-mini-4k-instruct \
  --tier 4090 --engines rullur \
  --max-dph 0.60 --hard-cap-usd 2.00 --run-id 20260618-1009-phi3-loadverify
```

`RULLUR_DISABLE_CUDA_GRAPH=1` is the `run_cell.py` default, so capture is
off. Load succeeds; first bench request hits `Host copy size mismatch for
BufferId(127)`.

## What's expected to ship the fix

1. **input_ids buffer resize (primary) — SHIPPED, Closed by `d09e520`.** Root cause:
   a call-ordering bug in `SessionBackedModel::forward`
   (`crates/rullur-api/src/engine/session_model.rs`): `set_input(0, ...)` ran
   before `prepare_for_prefill(seq_len)`, so the host→device copy hit the
   4-byte decode-shaped `input_ids` buffer before it was grown to `[1, seq_len]`.
   Fix: call `prepare_for_prefill(seq_len)` first (only when `is_prefill`),
   then `set_input(0)` and `set_input(1)` — mirroring the correct order
   already in `tokenization.rs:96-104`. This closes the `N != 4` class for
   **all** architectures (Phi-3 AND LLaMA AND the CUDA-graph capture bug,
   which is the same static-1-token `input_ids` root). **Verified on LLaMA**
   (run `20260618-1318-tl-inputids-verify`, synthetic 5/5); Phi-3 confirmation
   pending the Phi-3 verify cell.
   Optional hardening (defense-in-depth, not done): make `copy_host_into_buffer`
   (`lib.rs:2969-2988`) auto-resize when `data.len() > record.shape.size_bytes()`.
2. **head_dim-96 flash support — UNVERIFIED but demoted (see Status #2).** The
   code-dive proved the live path routes to a runtime-head_dim flattened-GQA
   kernel (no 64/128 gate) whose inner loops are `for (int d=0; d<head_dim;
   d++)` — head_dim-agnostic — so an *arithmetic* head_dim=96 bug is
   unlikely. With #4 now identified as the real blocker (a CPU-bridge output
   reshape, independent of the CUDA flash kernel), head_dim-96 kernel
   correctness is no longer the leading suspect for the Phi-3 failure — but
   it remains *unverified* and must be confirmed by a passing Phi-3 verify
   cell (correct logits vs HF, not just "no crash"). The dead templated
   kernels (`bf16`/`fp8`/`v2`/`fused_rope`) still carry the silent
   `else { fprintf }` no-op and are a latent footgun for when those op types
   get wired up. P2 hardening tracked as task #14: Rust-side head_dim
   whitelists at the dead dispatch sites (`lib.rs:3168` BF16, `lib.rs:3287`
   FP8, `lib.rs:1836` PagedAttentionV2) so a future wiring fails loudly, +
   delete the stale `crates/rullur-cuda/src/flash_attention.rs`. Real
   head_dim-96 template arms are only needed once a decomposer actually emits
   those op types for a head_dim-96 model (deferred — dead code today).
3. **Phi-3 "load/serve hang" — RETRACTED.** See Status #3. The 1348/verify2
   cells wedged in vast.ai Bootstrap tar-extraction on bad instances; verify3
   ran its bench (reshape errors throughout) but lost its logs when
   `run_cell.py` was TaskStopped before cleanup. No rullur-side hang exists.
   The `a2541b0` payload (bounded `wait_for_server` curl + B2 log mirror)
   already prevents the lost-log-on-stall class going forward.
4. **vocab_size reshape mismatch (the REAL blocker) — Closed by `bfb0555`
   (verified GPU 2026-06-18).** See Status #4. Source the reshape/sampling
   vocab from the graph (`infer_vocab_size`) instead of the tokenizer, so it
   matches the lm_head output dim for models that pad the lm_head above the
   tokenizer vocab (Phi-3: 32064 vs ~32011). Fix is in `construction.rs`.
   **Verified** by run `20260618-2100-phi3-vocabfix-verify`: the
   `Using graph vocab_size=32064 (tokenizer reports 32011)` + `Inferred model
   config: … vocab=32064` log lines prove the fix is active; `grep -c
   "reshape output\|incompatible shapes"` = 0 (was a flood); synthetic 5/5
   with 13952 real input tokens + 599 real output tokens. Phi-3 is now the
   second verified architecture family after LLaMA.

#1 was the gate to Phi-3 (and LLaMA) serving — closed on LLaMA, and for Phi-3
it unblocked prefill. #3 (the "hang") is retracted — bad-instance Bootstrap
stalls + a lost verify3 log, not a rullur hang. **#4 is the real Phi-3
blocker** — a vocab_size mismatch between the tokenizer and the lm_head, fix
shipped, pending GPU verify. #2 (head_dim-96) stays unverified but demoted;
it will be confirmed (not assumed) by a passing Phi-3 verify cell.

## Commits

* `947eab1` rullur-api: split Phi-3 fused QKV / gate_up weights at load time (load)
* `bb2dfe1` / `a862fb0` phi graph + weight-load dispatch (load)
* `331529e` snapshot the 1009 load-verify cell ran against (load fixes + sharded-loader dispatch)
* `d09e520` reorder `forward()` — `prepare_for_prefill` before `set_input` (closes #1, verified LLaMA)
* `<this commit>` rullur-api: infer vocab_size from the graph output tensor (#4 fix, pending GPU verify)

## Cost

* Phi-3 load-verify cell (`20260618-1009-phi3-loadverify`): ~$0.34
  (54m28s on-instance × dph_total 0.3756)