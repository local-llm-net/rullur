---
run_id: 20260617-2243-phi3-local-loadtest
date: 2026-06-17
engine: rullur
model: microsoft/Phi-3-mini-4k-instruct
gpu: CPU (local, no GPU)
commands:
  - "cargo run --release --example test_phi3_loading"
status: pass
cost_usd: 0.00
commits: [947eab1]
finding_refs: [PHI3_WEIGHT_COUNT_MISMATCH.md, RULLUR_LLAMA_ONLY.md]
tags: [phi3, weights, loader, sharding, de-risk, local]
---

# Phi-3 local weight-load de-risk (free, pre-GPU)

## What was run

Free local CPU load test via `cargo run --release --example test_phi3_loading`.
This builds `rullur-model-loader` from the working tree (which includes the
uncommitted sharded-safetensors dispatch fix, DECISIONS.md D003, plus `947eab1`)
and exercises `ModelWeights::from_safetensors_dir("models/phi3-mini", …)` on the
**real sharded** phi3-mini weights (2 shards + `model.safetensors.index.json`) —
the exact dir-loader the `model_loader.rs` sharding fix routes to. Run as a free
de-risk before the paid GPU phi3 load cell. (62 GB RAM, 46 GB free — no OOM risk;
~7.6 GB bf16 → ~15 GB f32.)

## Results

```
Loaded 195 tensors in 13.19s
Expected 195 weights (fused format), got 195 weights
Found 195/195 expected weights
Sample weight sizes (F32 after conversion):
  model.embed_tokens.weight:           98500608 elements [OK]
  model.layers.0.self_attn.qkv_proj.weight: 28311552 elements [OK]  (= 3 * 3072^2)
  model.layers.0.self_attn.o_proj.weight:    9437184 elements [OK]  (= 3072^2)
  model.layers.0.mlp.gate_up_proj.weight:    50331648 elements [OK] (= 2 * 8192 * 3072)
  model.layers.0.mlp.down_proj.weight:       25165824 elements [OK]  (= 8192 * 3072)
  ... all sample shapes OK
BF16 -> F32 conversion successful!
All 195 weights loaded and validated successfully!
```

No GPU, no spend. Build (release) 43.8 s; load 13.2 s.

## Outcome / decision

Confirms `from_safetensors_dir` correctly follows `model.safetensors.index.json`
across both shards and yields all 195 fused tensors with correct shapes and
bf16→f32 conversion — the correctness foundation for **D003** (the dispatch that
chooses `from_safetensors_dir` when an index is present) and for **`947eab1`**'s
fused-qkv/gate_up split assumption. The sharding fix's target (dir loader on
real sharded phi3) is verified on real weights, **for free**, before any GPU
spend.

Caveat: this exercises the `rullur-model-loader` dir loader directly, *not* the
`rullur-api` `load_weights` dispatch (which is trivial conditional logic on top)
nor `load_phi_weights`'s 291→195 graph resolution. The full end-to-end
(dispatch + graph build + `load_phi_weights` split + forward + CUDA op fallback
count = 0) is what the GPU phi3 cell validates.

## Next

Commit iteration-1 work on a branch; build a fresh B2 snapshot from HEAD via
`build_snapshot.py`; run the phi3 load cell on a 4090 to confirm end-to-end load
with fallback count = 0 (D007). Separately, run the CUDA-graph cell on
tinyllama-1.1b to validate `63768cc` (D006).