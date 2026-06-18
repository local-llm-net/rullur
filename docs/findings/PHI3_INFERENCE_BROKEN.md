# Finding: Phi-3 loads cleanly but inference is broken (input_ids buffer + head_dim-96 flash)

## Status

**Primary bug CLOSED by `d09e520` (verified on LLaMA 2026-06-18); secondary
RECLASSIFIED as NOT a live blocker (code-dive 2026-06-18).** Phi-3 **load** is
grid-verified working end-to-end on a 4090 (run `20260618-1009-phi3-loadverify`):
195 on-disk weights → 291 graph tensors (fused QKV/gate_up split, `947eab1`),
451-op graph, BF16 KV cache, Cuda backend, startup `fallback_count=0`. Phi-3
**inference** was broken by the universal input_ids ordering bug (#1, now
fixed); the head_dim-96 flash no-op (#2) is reclassified below.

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
   LLaMA-family. **Phi-3-specific confirmation pending** the Phi-3 verify cell
   on `d09e520` (run `20260618-<HHMM>-phi3-inputids-verify`).
2. **head_dim-96 flash-attention silent no-op — RECLASSIFIED: NOT a live
   Phi-3 blocker (code-dive 2026-06-18).** The original claim (466,080
   `FlashAttention` fallbacks from a head_dim-96 template no-op) is
   inconsistent with the live dispatch. The live `MicroOpType::FlashAttention`
   path (`rullur-cuda/src/lib.rs:656-672` → `execute_flash_attention_native`
   @ `lib.rs:1544-1833`) routes to `attention_helpers.cu` flattened-GQA
   kernels (`launch_flattened_attention_gqa_fp32` / `_decode_gqa_fp32` /
   `_decode_gqa_bf16_cache`) that take `head_dim` as a **runtime int with no
   64/128 restriction and no silent no-op** — head_dim=96 already works. The
   templated `bf16`/`fp8`/`v2`/`fused_rope` kernels with the
   `else { fprintf(...); }` no-op are **dead on the live path** (no decomposer
   emits `Bf16FlashAttention`/`Fp8FlashAttention`; `FlashAttentionV2` is only
   called from tests). Moreover the `FlashAttention` arm is `.map(|_| true)`
   and `execute_micro_op` (`lib.rs:3516-3528`) only records a fallback on
   `Ok(false)` — so the `FlashAttention` counter **cannot** increment under
   current dispatch (Ok(true) or Err, never Ok(false); no internal
   `record_fallback`). The 466,080 figure is a counter artifact of the
   error-flood state (the run itself concedes "GPU idle… counter increments
   only, not real compute"), not a real head_dim no-op. **So #1 is likely the
   ONLY Phi-3 blocker.** The dead templated kernels are still a latent footgun
   for when those op types get wired up — hardening (Rust-side head_dim
   whitelists at `lib.rs:3168`/`:3287`/`:1836`, + delete stale
   `flash_attention.rs`) tracked as task #14 (P2 cleanup, not a blocker). The
   Phi-3 verify cell will confirm definitively: if Phi-3 serves with
   fallback_count=0, the reclassification holds.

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
2. **head_dim-96 flash support — RECLASSIFIED: not a live blocker (see Status
   #2).** The dead templated kernels (`bf16`/`fp8`/`v2`/`fused_rope`) still
   carry the silent `else { fprintf }` no-op and are a latent footgun for when
   those op types get wired up. P2 hardening tracked as task #14: Rust-side
   head_dim whitelists at the dead dispatch sites (`lib.rs:3168` BF16,
   `lib.rs:3287` FP8, `lib.rs:1836` PagedAttentionV2) so a future wiring fails
   loudly, + delete the stale `crates/rullur-cuda/src/flash_attention.rs`.
   Real head_dim-96 template arms are only needed once a decomposer actually
   emits those op types for a head_dim-96 model (deferred — dead code today).

#1 was the gate to Phi-3 (and LLaMA) serving — now closed. #2 is no longer
considered a live gate (the live flattened-GQA kernel handles head_dim=96 at
runtime); it is a latent footgun on dead kernels, hardened as P2 cleanup.

## Commits

* `947eab1` rullur-api: split Phi-3 fused QKV / gate_up weights at load time (load)
* `bb2dfe1` / `a862fb0` phi graph + weight-load dispatch (load)
* `331529e` snapshot this cell ran against (load fixes + sharded-loader dispatch)

## Cost

* Phi-3 load-verify cell (`20260618-1009-phi3-loadverify`): ~$0.34
  (54m28s on-instance × dph_total 0.3756)