# Finding: rullur engine v0.1.0 supports only the LLaMA architecture

## Status

Open. Material constraint on grid coverage.

## Observed behaviour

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
| `phi-3-mini:rullur:4090`          | phi    | fail (this finding) |
| `gemma-2-2b:rullur:4090`          | gemma  | blocked (will hit the same error if attempted) |
| `llama-3.1-8b:rullur:a100`        | llama  | not yet attempted (gated HF model) |

So rullur is currently runnable for 2 of 4 cells in the grid (both
llama). The other engines (vllm, sglang, max) have broader architecture
support and should be the comparison baseline until rullur grows phi /
gemma codepaths.

## What's expected to ship the fix

The error originates in rullur-api's model_loader. To add a new arch:

1. New module under `crates/rullur-api/src/models/<arch>.rs` defining the
   forward graph (probably mirrors the llama module's structure).
2. Wiring in `crates/rullur-api/src/model_loader.rs` to dispatch on
   `arch` and instantiate the new module.
3. Tests that load a small HF model checkpoint of that family.

Out of scope for the grid-orchestration plan — file as a rullur-team
task. Until then, restrict the grid's rullur cells to llama models.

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
