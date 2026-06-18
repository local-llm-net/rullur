# Finding: Phi-3 loads cleanly but inference is broken (input_ids buffer + head_dim-96 flash)

## Status

**Primary bug FIXED (pending GPU verify); secondary still Open.** Phi-3
**load** is grid-verified working end-to-end on a 4090 (run
`20260618-1009-phi3-loadverify`): 195 on-disk weights → 291 graph tensors
(fused QKV/gate_up split, `947eab1`), 451-op graph, BF16 KV cache, Cuda
backend, startup `fallback_count=0`. But Phi-3 **inference is broken** by two
distinct bugs, in order of severity:

1. **`Host copy size mismatch for BufferId(N): N != 4` at `set_input_ids`
   (PRIMARY) — UNIVERSAL ordering bug, fix applied, pending verify.** NOT
   phi-specific. `SessionBackedModel::forward` called `set_input(0, ...)`
   (the host→device copy) **before** `prepare_for_prefill(seq_len)` (the
   resize). The `input_ids` device buffer is allocated at the decode shape
   `[1,1] U32` = **4 bytes for every model** (LLaMA `model_loader.rs:865` and
   Phi `:940` are identical), so ANY prefill chunk > 1 token copies
   `seq_len*4` bytes into a 4-byte buffer and is rejected by the strict
   size-equality check in `copy_host_into_buffer` (`rullur-cuda/src/lib.rs:2969-2988`).
   Decode (seq_len=1) works because 4==4 — which is why only the first
   (prefill) step died. The earlier "does NOT hit LLaMA-family" claim was
   wrong: the documented LLaMA success is from binary `0c574cc` (2026-06-12);
   current HEAD was unverified, and the code-dive found **no** immunity path
   — LLaMA prefill is almost certainly broken on HEAD too (H1). Same root as
   the CUDA-graph capture bug class (`KV_CACHE_AND_GRAPH_CAPTURE.md`). **Fix
   applied in this change:** reorder `forward()` to call
   `prepare_for_prefill(seq_len)` before `set_input`, mirroring the
   already-correct embeddings path (`tokenization.rs:96-104`). `cargo check
   -p rullur-api` clean. **Pending a TinyLlama capture-off verify cell** to
   confirm the fix and disambiguate H1 vs H2.
2. **head_dim-96 flash-attention silent no-op (LATENT, phi-specific, Open).**
   Phi-3 has head_dim = 3072/32 = **96**. The flash-attention kernels template
   only head_dim 64/128 with a silent `else { fprintf(...); }` no-op (void
   launchers). Post-bench `fallback_count` jumped 0 → **466,080**, all
   `{"FlashAttention": 466080}`, and the decode loop floods
   `Failed to reshape output: ShapeError/IncompatibleShape`. This is the
   phi-specific bug; it would surface after #1 is fixed. Fix = add a
   head_dim-96 template to the flash kernels, or (minimal) convert the
   silent `else` to a loud `return cudaError` + Rust-side head_dim pre-check.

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

1. **input_ids buffer resize (primary) — FIX APPLIED (this change).** Root cause:
   a call-ordering bug in `SessionBackedModel::forward`
   (`crates/rullur-api/src/engine/session_model.rs`): `set_input(0, ...)` ran
   before `prepare_for_prefill(seq_len)`, so the host→device copy hit the
   4-byte decode-shaped `input_ids` buffer before it was grown to `[1, seq_len]`.
   Fix: call `prepare_for_prefill(seq_len)` first (only when `is_prefill`),
   then `set_input(0)` and `set_input(1)` — mirroring the correct order
   already in `tokenization.rs:96-104`. This closes the `N != 4` class for
   **all** architectures (Phi-3 AND LLaMA AND the CUDA-graph capture bug,
   which is the same static-1-token `input_ids` root). Pending GPU verify.
   Optional hardening (defense-in-depth): make `copy_host_into_buffer`
   (`lib.rs:2969-2988`) auto-resize when `data.len() > record.shape.size_bytes()`.
2. **head_dim-96 flash support (latent, Open).** Add a head_dim-96 template to
   the flash-attention kernels (or at minimum convert the silent `fprintf`-and
   -continue `else` to a loud `return cudaError` so an unsupported head_dim
   fails loudly instead of silently producing garbage). The latter is the
   `fprintf`→`cudaError` P2 item (`fp8_flash_attention.cu:159`,
   `bf16_flash_attention.cu:152`, `flash_attention_v2.cu:454,487`,
   `fused_rope_flash_attention.cu:275`); real head_dim-96 support is the
   proper fix. Either way, the Rust wrappers should pre-check head_dim
   before dispatching to a void launcher.

#1 is the gate to Phi-3 (and LLaMA) serving; #2 is the gate to Phi-3 serving
*correctly* once #1 lands.

## Commits

* `947eab1` rullur-api: split Phi-3 fused QKV / gate_up weights at load time (load)
* `bb2dfe1` / `a862fb0` phi graph + weight-load dispatch (load)
* `331529e` snapshot this cell ran against (load fixes + sharded-loader dispatch)

## Cost

* Phi-3 load-verify cell (`20260618-1009-phi3-loadverify`): ~$0.34
  (54m28s on-instance × dph_total 0.3756)