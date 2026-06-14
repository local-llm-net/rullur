# Phi-3 rullur load: graph tensor IDs vs weight names count mismatch

## Status

Open. rullur-model-loader internal — `PhiModel::allocate_weights`
emits more weight tensors than `PhiWeightNames::all_names()` accounts
for. Hits after `bb2dfe1` (graph dispatch) and `a862fb0` (weight-load
dispatch) unblock phi-3 at the API layer.

## Observed

Cell `20260613-184700-phi3-wl-v2`:

```
INFO  model_loader: Loading model: Phi-3-mini-4k-instruct
INFO  model_loader: Model metadata: Phi architecture, 32 layers, 3072 hidden size
INFO  model_loader: Loaded 195 weight tensors
INFO  model_loader: Initializing backend: Cuda
INFO  model_loader: KV cache initialized batch=1
INFO  model_loader: Building compute graph...
INFO  model_loader: Built graph with 451 ops, 775 tensors
INFO  model_loader: Creating inference session...
INFO  model_loader: Loading weights into session...
Error: Failed to load model: Internal server error:
  Weight tensor count mismatch: graph has 291 tensor IDs,
  expected 195 weights
```

* 195 = count of weight tensors in the HF safetensors file
  (matches `PhiWeightNames::all_names()`)
* 291 = count of "weight tensor IDs" the PhiModel's
  `allocate_weights()` returned to the loader
* Difference: 96 — the graph allocates 96 more "weight" slots than
  the safetensors file knows how to fill.

The Phi-3 weight count check is at
`crates/rullur-api/src/model_loader.rs:707-712` after the dispatch
fix:

```rust
let weight_names = PhiWeightNames::new(metadata.num_layers); // 195
...
if weight_tensor_ids.len() != all_names.len() {
    return Err(ApiError::Internal(format!(
        "Weight tensor count mismatch: graph has {} tensor IDs, expected {} weights",
```

## Likely cause

Phi-3 ships its q/k/v projection as a single fused `qkv_proj.weight`
tensor (one per layer), but `PhiModel` in rullur-model-loader probably
allocates separate q/k/v graph tensors (one per dimension) when
building the compute graph. 32 layers × (3 fused tensors → 9 split
graph tensors) doesn't quite add up to 96 but the structural class
is the same kind of mismatch: graph topology assumes split projections,
safetensors ships fused projections, and the weight-name list (195)
follows the file, not the graph (291).

Resolutions, in order of effort:

1. Have `load_weights_for_metadata`'s Phi branch chunk-split the
   fused qkv weight into the graph's separate q/k/v tensor IDs.
2. Have `PhiModel::allocate_weights` fuse q/k/v back into a single
   graph tensor (matches the file layout directly).
3. Ship a Phi-3-mini-specific tensor-rename pre-pass that mirrors
   `transformers`' Phi3 → Llama conversion.

Out of scope for the grid-orchestration session.

## Cost

Cell billed $0.092. vllm baseline on the same cell produced real
numbers (synth 5/5, 107 t/s; sharegpt 6/6, 109 t/s) — so the cell
isn't a complete loss, just no rullur datapoint for phi-3.
