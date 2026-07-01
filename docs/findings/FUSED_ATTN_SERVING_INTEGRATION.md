# Finding: FusedRopeFlashAttention serving integration — step_chunked panic

## Status

**CLOSED by `8dd87e4` (infer_num_layers fix), verified GPU run
`20260701-052846-cell`.** The root cause was `infer_num_layers` not
recognizing `FusedRopeFlashAttention` → KV cache created with 32 layers
instead of 24 → NaN logits → argmax panic. Fix: add `FusedRopeFlashAttention`
to `infer_num_layers`/`infer_num_heads`/`infer_num_kv_heads`/`infer_head_dim`.

The fused path now serves correctly (6/6 raw-greedy coherent, 8/8 compat
smoke pass). Output is FP-noise (not byte-identical to the unfused path)
due to temp buffer RoPE — same pattern as FusedQKV (D018).

## Root cause

The serving engine's chunked step loop (`step_chunked.rs:146`) traverses the
graph expecting `FlashAttention` ops for KV cache layer counting. When
`RULLUR_FUSED_ATTN=1`, the decomposer emits `FusedRopeFlashAttention` instead
of `RoPE` + `FlashAttention`, which changes the graph topology (fewer ops, no
`q_rope`/`k_rope` intermediate tensors). The step loop panics because its layer
counting logic doesn't recognize `FusedRopeFlashAttention`.

## Fix approach

The serving engine's step loop and KV cache layer counter need to recognize
`FusedRopeFlashAttention` as an attention op, just like `FlashAttention` and
`PagedAttentionV2`. The `attn_layer_counter` in `CudaBackend` (lib.rs:206) is
incremented inside `execute_flash_attention_native` — the fused dispatch's
fallback calls `execute_flash_attention_native` (which increments the counter),
but the serving engine's step_chunked.rs also traverses the graph independently
and doesn't know about `FusedRopeFlashAttention`.

The fix: teach `step_chunked.rs` (and the serving engine's graph traversal) to
recognize `FusedRopeFlashAttention` as an attention op for layer counting.

## Refs

- `crates/rullur-executor/src/serving_engine/step_chunked.rs:146` (panic site)
- `crates/rullur-cuda/src/lib.rs:206` (attn_layer_counter)
- `crates/rullur-decomposer/src/qwen.rs:148` (fused path emission)
- D041 (FusedRopeFlashAttention wired)
- D042 (serving integration needs step_chunked fix)