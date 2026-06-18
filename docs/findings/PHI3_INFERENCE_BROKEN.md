# Finding: Phi-3 loads cleanly but inference is broken (input_ids buffer + head_dim-96 flash)

## Status

**Open.** Phi-3 **load** is grid-verified working end-to-end on a 4090 (run
`20260618-1009-phi3-loadverify`): 195 on-disk weights → 291 graph tensors
(fused QKV/gate_up split, `947eab1`), 451-op graph, BF16 KV cache, Cuda
backend, startup `fallback_count=0`. But Phi-3 **inference is completely
broken** — every bench request dies before any GPU compute. Phi-3 is **not**
a second end-to-end-verified family; LLaMA-family remains the only serving
slice (see `RULLUR_LLAMA_ONLY.md`).

Two distinct bugs are exposed, in order of severity:

1. **`Host copy size mismatch for BufferId(127): N != 4` at `set_input_ids`
   (PRIMARY blocker).** The `input_ids` device buffer is statically sized for
   1 token (4 bytes) and is not resized for variable-length prefill. The very
   first step of every request — host→device copy of the prompt — fails:
   `148 != 4` (37-token prompt), `12 != 4` (3-token prompt). This is the same
   *bug class* as the CUDA-graph capture break (`KV_CACHE_AND_GRAPH_CAPTURE.md`),
   but it reproduces here with **capture OFF** (`RULLUR_DISABLE_CUDA_GRAPH=1`).
   It does **not** hit LLaMA-family (TinyLlama/SmolLM2 serve fine capture-off),
   so the trigger is phi-specific (head_dim 96? graph construction? buffer
   sizing keyed on something phi differs on) — needs a code-dive, not yet
   root-caused.
2. **head_dim-96 flash-attention silent no-op (LATENT — would block even
   after #1).** Phi-3 has head_dim = 3072/32 = **96**. The flash-attention
   kernels template only head_dim 64/128 with a silent `else { fprintf(...); }`
   no-op (void launchers). Post-bench `fallback_count` jumped 0 → **466,080**,
   all `{"FlashAttention": 466080}`, and the decode loop floods
   `Failed to reshape output: ShapeError/IncompatibleShape`. Even with the
   input_ids bug fixed, flash attention would silently no-op for head_dim 96
   → garbage.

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

1. **input_ids buffer resize (primary).** Find where the `input_ids` device
   buffer is allocated (static 1-token / 4-byte size) and why it resizes for
   LLaMA-family but not Phi-3. Likely in `crates/rullur-api/src/engine/`
   (buffer management / `set_input_ids`) or a phi-specific graph-construction
   quirk. The fix should resize the host→device copy target to the actual
   prefill length (the same shape the CUDA-graph capture bug needs — a
   static-shape buffer-resize path). Investigate why LLaMA-family is immune.
2. **head_dim-96 flash support (latent).** Add a head_dim-96 template to the
   flash-attention kernels (or at minimum convert the silent `fprintf`-and-
   -continue `else` to a loud `return cudaError` so an unsupported head_dim
   fails loudly instead of silently producing garbage). The latter is the
   `fprintf`→`cudaError` P2 item (`fp8_flash_attention.cu:159`,
   `bf16_flash_attention.cu:152`, `flash_attention_v2.cu:454,487`,
   `fused_rope_flash_attention.cu:275`); real head_dim-96 support is the
   proper fix. Either way, the Rust wrappers should pre-check head_dim
   before dispatching to a void launcher.

Both must be fixed before Phi-3 can serve. The input_ids bug is the gate.

## Commits

* `947eab1` rullur-api: split Phi-3 fused QKV / gate_up weights at load time (load)
* `bb2dfe1` / `a862fb0` phi graph + weight-load dispatch (load)
* `331529e` snapshot this cell ran against (load fixes + sharded-loader dispatch)

## Cost

* Phi-3 load-verify cell (`20260618-1009-phi3-loadverify`): ~$0.34
  (54m28s on-instance × dph_total 0.3756)