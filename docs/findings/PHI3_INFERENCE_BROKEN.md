# Finding: Phi-3 loads cleanly but inference is broken (input_ids buffer + head_dim-96 flash)

## Status

**Primary bug CLOSED by `d09e520` (verified on LLaMA 2026-06-18). Phi-3 still
does NOT serve — a phi-specific hang remains (Open, unverified).** Phi-3
**load** is grid-verified working end-to-end on a 4090 (run
`20260618-1009-phi3-loadverify`): 195 on-disk weights → 291 graph tensors
(fused QKV/gate_up split, `947eab1`), 451-op graph, BF16 KV cache, Cuda
backend, startup `fallback_count=0`. Phi-3 **inference** was blocked by the
universal input_ids ordering bug (#1, now fixed on LLaMA), but a Phi-3 verify
cell on `d09e520` (run `20260618-1348-phi3-inputids-verify`) **timed out** —
Phi-3 gets past the prefill copy (the old `Host copy size mismatch` is gone)
and then hangs in load/serve. So input_ids is **not** the only Phi-3 blocker.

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
2. **head_dim-96 flash-attention — UNVERIFIED, possibly still live (was
   overclaimed "not a blocker").** The 2026-06-18 code-dive established only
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
3. **Phi-3 load/serve HANG (Open, unverified — server log lost).** Run
   `20260618-1348-phi3-inputids-verify` (snapshot `d09e520`) timed out at 25
   min with no marker and an empty results bucket. The rullur server log was
   destroyed with the instance (the per-engine log is uploaded only at
   cleanup, which never ran; `wait_for_server`'s curl had no `--max-time`, so
   a server that binds-but-hangs blocked the poll forever). The hang is
   somewhere after the config is written — load or first request. A re-run
   with the `a2541b0` payload (bounded curl + log mirror) will capture the
   actual error. Suspects: head_dim-96 kernel correctness (#2), the phi graph,
   sliding-window attention (phi-3 uses SWA), or the BF16 decode-cache path.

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

Inference phase (every request fails at the first step, before GPU compute):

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
2. **head_dim-96 flash support — UNVERIFIED (see Status #2).** The code-dive
   proved the live path routes to a runtime-head_dim flattened-GQA kernel (no
   64/128 gate); it did NOT prove that kernel is correct for head_dim=96. The
   `20260618-1348` Phi-3 cell hung, so head_dim-96 kernel correctness (hang?
   wrong output?) is the leading suspect for the remaining Phi-3 blocker and
   MUST be confirmed by the re-run with the `a2541b0` payload. The dead
   templated kernels (`bf16`/`fp8`/`v2`/`fused_rope`) still carry the silent
   `else { fprintf }` no-op and are a latent footgun for when those op types
   get wired up. P2 hardening tracked as task #14: Rust-side head_dim
   whitelists at the dead dispatch sites (`lib.rs:3168` BF16, `lib.rs:3287`
   FP8, `lib.rs:1836` PagedAttentionV2) so a future wiring fails loudly, +
   delete the stale `crates/rullur-cuda/src/flash_attention.rs`. Real
   head_dim-96 template arms are only needed once a decomposer actually emits
   those op types for a head_dim-96 model (deferred — dead code today).

#1 was the gate to Phi-3 (and LLaMA) serving — closed on LLaMA, and for Phi-3
it unblocked prefill but exposed a further phi-specific hang (#3). #2 is
unverified, not dismissed — head_dim-96 kernel correctness is the leading
suspect for #3 and will be pinned by the re-run with the observability fix.

## Commits

* `947eab1` rullur-api: split Phi-3 fused QKV / gate_up weights at load time (load)
* `bb2dfe1` / `a862fb0` phi graph + weight-load dispatch (load)
* `331529e` snapshot this cell ran against (load fixes + sharded-loader dispatch)

## Cost

* Phi-3 load-verify cell (`20260618-1009-phi3-loadverify`): ~$0.34
  (54m28s on-instance × dph_total 0.3756)