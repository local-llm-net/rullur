---
run_id: 20260618-2100-phi3-vocabfix-verify
date: 2026-06-18
engine: rullur
model: microsoft/Phi-3-mini-4k-instruct
gpu: RTX-4090 (sm_89)
driver_cuda: "550.120 / 12.4"
cell_id: phi-3-mini:rullur:4090
commands:
  - "scripts/run_cell.py --cell-id phi-3-mini:rullur:4090 --hf-name microsoft/Phi-3-mini-4k-instruct --tier 4090 --engines rullur --max-dph 0.60 --hard-cap-usd 2.00 --run-id 20260618-2100-phi3-vocabfix-verify"
status: pass
cost_usd: 0.129
commits: [bfb0555]
finding_refs: [PHI3_INFERENCE_BROKEN.md, KV_CACHE_OUT_OF_SLOTS_LOG_FLOOD.md]
tags: [phi3, parity, vocab-size, reshape, second-architecture, kv-cache, logging]
---

# 20260618-2100-phi3-vocabfix-verify

## What was run

Phi-3-mini-4k-instruct verify cell on the **`bfb0555`** snapshot — the
`vocab_size` reshape fix. Purpose: confirm Phi-3 serves end-to-end on CUDA
after the fix that sources the decode-output reshape vocab from the **graph**
(`Engine::infer_vocab_size`, the lm_head logits dim = 32064) instead of the
tokenizer (~32011). 4090, sm_89, capture OFF. Instance 41544917.
Binary `rullur-cuda-release-bfb0555` (newest by mtime, pulled by the cell).

## Results

| Suite     | Engine | OK/Total | TTFT p50 | TPOT p50 | Throughput p50 | input tok | output tok | wall (s) | errors |
|-----------|--------|---------:|---------:|---------:|---------------:|----------:|----------:|---------:|-------:|
| synthetic | rullur | 5/5      | 276.6 ms | 24.6 ms  | 40.7 tok/s    | 13952     | 599       | 14.03    | 0      |
| sharegpt  | rullur | 2/6      | 135.4 ms | 21.9 ms  | 45.5 tok/s    | 0         | 254       | 5.57     | 4 (empty-string) |

Marker `SUCCESS cell=phi-3-mini:rullur:4090 rc=0`. Cost $0.129. Load ~20 s.

**Fix confirmed active on the live path** (from `onstart.log`):

```
INFO rullur_api::engine::construction: Using graph vocab_size=32064 (tokenizer reports 32011); reshape/sampling use the graph value
INFO rullur_api::engine::construction: Inferred model config: 32 layers, 32 heads, 32 kv_heads, head_dim=96, hidden=3072, vocab=32064, 32 layer boundaries found
INFO rullur_api::model_loader: ✓ Model loaded successfully!
```

**Zero reshape errors** — `grep -c "reshape output\|incompatible shapes"` = 0
(was a flood on every step pre-fix). The decode reshape
`Array2::from_shape_vec((1, 32064), output of len 32064)` now matches.

## Outcome / decision

**Phi-3 SERVES — the second verified architecture family after LLaMA.** This
closes the Phi-3 milestone. Synthetic 5/5 with **real input tokens (13952)** and
**real output tokens (599)**, zero request errors. The `bfb0555` fix
(`Engine::infer_vocab_size` — source the reshape/sampling vocab from the graph
output tensor's trailing dim, not the tokenizer) is **verified on GPU**.

The root cause was a `vocab_size` mismatch: `SessionBackedModel.vocab_size` was
sourced from `tokenizer.get_vocab_size(true)` (~32011 for Phi-3: base BPE
32000 + 11 added tokens), but the graph's lm_head output has `metadata.vocab_size`
= **32064** (config.json; Phi-3 pads the lm_head/embedding above the tokenizer
vocab — the trailing ~53 ids are reserved/unused). So the decode reshape
`from_shape_vec((1, 32011), output of len 32064)` failed with `incompatible
shapes` on every step. LLaMA-family worked only because its tokenizer size
equals its config size (no padding gap) — the bug was latent there.

`PHI3_INFERENCE_BROKEN.md` #4 → **Closed by `bfb0555`** (this run). #3 ("hang")
already retracted in the same commit as the fix (was bad-instance Bootstrap
stalls + a lost verify3 log, not a rullur hang).

**sharegpt 2/6 empty-string reproduces identically to TinyLlama**
(`20260618-1833-tl-decodebatch-regress`: 2/6, 0 input tokens, 4 empty errors) →
confirmed harness/dataset issue, **not** a Phi-3 regression and **not** the
vocab fix. The 2 successful sharegpt requests produced 254 real output tokens.

**New finding filed — `KV_CACHE_OUT_OF_SLOTS_LOG_FLOOD.md` (P2):** the
`onstart.log` is **197 MB** of `Step error: Backend error: CUDA KV cache out of
slots: request_id=N (max_slots=1). All slots are occupied...` — **682,541
lines** (~48K/s). The batch=1 KV cache (gpu_max_batch=1) rejects concurrent bench
requests every step until the active one finishes; the rejection is logged at
**ERROR level on every step** (busy-loop). It is **non-fatal** — the waiting
requests eventually get the slot and complete (synthetic `requests_error: 0`),
but the ERROR-level flood wastes I/O, inflates the log 1000×, and risks masking
real errors. Orthogonal to the vocab fix (KV-slot logic, unchanged by `bfb0555`)
and pre-existing — Phi-3 just never ran long enough pre-fix to expose it. Likely
also present on LLaMA runs (same batch=1 + concurrent-bench pattern).

## Next

- `KV_CACHE_OUT_OF_SLOTS_LOG_FLOOD.md`: downgrade the "out of slots" rejection
  to DEBUG/TRACE (or rate-limit) so it stops flooding at ERROR — a perf + logging
  hygiene win (and removes a real-error-masking risk). Separate commit.
- head_dim-96 flash kernel correctness (`PHI3_INFERENCE_BROKEN.md` #2) stays
  **unverified** — Phi-3 serves, but "correct logits vs HF" is not yet pinned.
  A future correctness cell would compare rullur vs HF logits on a short Phi-3
  prompt. Demoted (the reshape was the blocker, not the kernel).
- SWA gap (`PHI3_SWA_NOT_MODELED.md`, P3) remains for >2048-token contexts.