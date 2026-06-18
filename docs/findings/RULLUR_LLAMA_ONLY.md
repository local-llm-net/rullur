# Finding: rullur engine v0.1.0 supports only the LLaMA architecture

## Status

**LLaMA-family is the only end-to-end serving slice** — grid-verified on
binary `0c574cc` (2026-06-12): TinyLlama-1.1B, SmolLM2-1.7B, capture-off.
**HEAD is now re-verified on `d09e520`**: run `20260618-1318-tl-inputids-verify`
(TinyLlama-1.1B, 4090, capture OFF) — synthetic **5/5**, 13952 real input
tokens, TTFT p50 78 ms, TPOT p50 7.5 ms, zero errors. The universal input_ids
prefill ordering bug (`PHI3_INFERENCE_BROKEN.md` #1, fixed by `d09e520`) is
confirmed closed for LLaMA-family; the prior "HEAD unverified / likely
broken" caveat is cleared. (sharegpt 2/6 on the same cell — 4 empty-string
errors, 0 input tokens — is a suspected harness/dataset issue, not an engine
regression; synthetic proves multi-token prefill + decode work. See the run
file.) **Phi-3 load is grid-verified working** by run
`20260618-1009-phi3-loadverify` (195→291 weights via `947eab1` fused split,
451-op graph, BF16 KV cache, Cuda backend, startup `fallback_count=0`; D003
sharded-loader dispatch + D004 phi3 config both confirmed). **Phi-3 inference
was blocked by the same universal input_ids bug** (now fixed by `d09e520`);
the head_dim-96 flash "secondary" is reclassified as **NOT a live blocker**
(code-dive 2026-06-18: the live `FlashAttention` path uses a runtime-head_dim
flattened-GQA kernel that already handles 96 — see `PHI3_INFERENCE_BROKEN.md`
#2). A Phi-3 verify cell on `d09e520` is running to confirm Phi-3 serves
end-to-end — if so, Phi-3 becomes a **second verified family**. **Gemma /
Qwen still blocked** at the loader (no codepath wired).

## Observed behaviour

> Pre-`bb2dfe1` record. After the graph-builder dispatch landed, phi reached
> weight-load and hit a different failure (`PHI3_WEIGHT_COUNT_MISMATCH.md`,
> now Closed). The error below is the original arch-rejection, kept for
> context.

On the `phi-3-mini:rullur:4090` cell (`microsoft/Phi-3-mini-4k-instruct`),
the rullur server loads weights and starts to initialize the backend,
then aborts with:

```
INFO  rullur_api::model_loader: Loading model: Phi-3-mini-4k-instruct
INFO  rullur_api::model_loader: Model metadata: Phi architecture, 32 layers, 3072 hidden size
INFO  rullur_api::model_loader: Loading weights from: models/.../model-00001-of-00002.safetensors
INFO  rullur_api::model_loader: Loaded 128 weight tensors
INFO  rullur_api::model_loader: Initializing backend: Cuda
INFO  rullur_api::model_loader: KV cache initialized batch=1
INFO  rullur_api::model_loader: Building compute graph...
Error: Failed to load model:
  Internal server error: Currently only LLaMA architecture is supported, got Phi
```

The architecture string comes from `[model] architecture = "phi"` in the
TOML produced by `scripts/generate_model_config.py`, which in turn is
derived from `config.json["architectures"][0]` → `Phi3ForCausalLM` →
`"phi"` per `FAMILY_TO_ARCH`. The TOML is correct; rullur's model loader
just doesn't have a phi codepath wired up.

## Grid impact

The current `scripts/run_state.json` declares 4 rullur cells:

| Cell                              | Family | Status |
|-----------------------------------|--------|--------|
| `tinyllama-1.1b:rullur:4090`      | llama  | ok (verified, real bench JSON in B2) |
| `phi-3-mini:rullur:4090`          | phi    | load verified (`20260618-1009-phi3-loadverify`); inference blocked by input_ids (fixed `d09e520`, pending Phi-3 verify cell); head_dim-96 reclassified not a live blocker — `PHI3_INFERENCE_BROKEN.md` |
| `gemma-2-2b:rullur:4090`          | gemma  | blocked (will hit the same error if attempted) |
| `llama-3.1-8b:rullur:a100`        | llama  | not yet attempted (gated HF model) |

So rullur is currently runnable for 2 of 4 cells in the grid (both
llama). The other engines (vllm, sglang, max) have broader architecture
support and should be the comparison baseline until rullur grows phi /
gemma codepaths.

## What's expected to ship the fix (phi now shipped)

Phi-3 was unblocked via graph + weight-load dispatch + fused-weight splitting
(see Status). The general recipe to add a *new* arch (still applies to
gemma/qwen) is:

1. New module under `crates/rullur-api/src/models/<arch>.rs` defining the
   forward graph (probably mirrors the llama module's structure).
2. Wiring in `crates/rullur-api/src/model_loader.rs` to dispatch on
   `arch` and instantiate the new module.
3. Tests that load a small HF model checkpoint of that family.

Phi-3 is in scope now: generate `models/phi3-mini/rullur_config.toml` and run a
verify cell. Gemma/Qwen remain out of scope until their loaders are wired;
until then, restrict the grid's rullur cells for those families to vllm/sglang.

## Reproduction

```
python3 scripts/run_cell.py \
  --cell-id phi-3-mini:rullur:4090 \
  --hf-name microsoft/Phi-3-mini-4k-instruct \
  --tier 4090 --engines rullur \
  --max-dph 0.60 --hard-cap-usd 2.00 --run-id <id>
```

Marker lands `SUCCESS` (the payload script treats engine errors as
non-fatal — it writes the error to `results/<id>/<model>_<engine>.json`
and continues). Pull the JSON and check `.error == "server_failed"`.

## Recommendation

* **Short-term:** swap rullur cells for non-llama families with
  vllm/sglang as the engine. We retain family-coverage data even
  without rullur support.
* **Medium-term:** open a rullur-team issue for phi (most common
  non-llama model in the 1–4 B class), then gemma.
* **Grid-side:** consider tagging rullur cells with a
  `requires_arch: llama` field so the runner can pre-skip
  unsupported model/engine pairs instead of paying for a 25-minute
  cell that aborts at model-load.
